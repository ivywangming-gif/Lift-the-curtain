"""M1 natural-history GRUs; no labels, normalizers or decision thresholds here.

The existing frozen V2/V3 models are unchanged. These two implementations are
the requested shared-hand/action-conditioned M1 and its concatenation ablation.
Every sequence output is causal; caller-owned train-only scaling and frozen
configuration splits remain prerequisites for training and calibration.
"""
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class InputLayout:
    left: tuple
    right: tuple
    body: tuple
    action: tuple

    @classmethod
    def from_features(cls, names, groups):
        names, groups = list(map(str, names)), list(map(str, groups))
        if len(names) != len(groups) or len(set(names)) != len(names):
            raise ValueError("Feature schema is not one-to-one")
        allowed = {"left", "right", "body", "action"}
        if set(groups) != allowed:
            raise ValueError("Missing or extra natural-history feature groups")
        indices = {group: tuple(i for i, value in enumerate(groups) if value == group)
                   for group in allowed}
        if len(indices["left"]) != len(indices["right"]):
            raise ValueError("Shared hands require corresponding channels")
        # Sharing positional weights requires identical ordered semantics. This
        # does not synthesize a side ID or silently alter physical signs.
        canonical = lambda value: value.replace("left_", "hand_").replace(
            "right_", "hand_").replace("left/", "hand/").replace("right/", "hand/")
        left = [canonical(names[i]) for i in indices["left"]]
        right = [canonical(names[i]) for i in indices["right"]]
        if left != right:
            raise ValueError("Left/right feature ordering differs")
        return cls(**indices)


class ActionConditionedBimanualGRU(nn.Module):
    """Shared left/right GRU plus separate causal body and action histories."""

    targets = ("left", "right", "overall")

    def __init__(self, layout, hidden=48, body_hidden=32, action_hidden=16):
        super().__init__()
        for name in ("left", "right", "body", "action"):
            self.register_buffer(name + "_indices", torch.tensor(getattr(layout, name)), persistent=True)
        self.action_encoder = nn.GRU(len(layout.action), action_hidden, batch_first=True)
        self.hand_encoder = nn.GRU(len(layout.left) + action_hidden, hidden, batch_first=True)
        self.body_encoder = nn.GRU(len(layout.body) + action_hidden, body_hidden, batch_first=True)
        self.side_head = nn.Sequential(nn.Linear(2 * hidden + body_hidden + action_hidden, hidden),
                                       nn.ReLU(), nn.Linear(hidden, 1))

    def sequence_logits(self, x):
        action, _ = self.action_encoder(x.index_select(-1, self.action_indices))
        left = torch.cat((x.index_select(-1, self.left_indices), action), -1)
        right = torch.cat((x.index_select(-1, self.right_indices), action), -1)
        # Both hands pass through the very same parameter tensors.
        hands, _ = self.hand_encoder(torch.cat((left, right), 0))
        left, right = hands.chunk(2, dim=0)
        body, _ = self.body_encoder(torch.cat((x.index_select(-1, self.body_indices), action), -1))
        left_score = self.side_head(torch.cat((left, right, body, action), -1)).squeeze(-1)
        right_score = self.side_head(torch.cat((right, left, body, action), -1)).squeeze(-1)
        # Route semantics: at least one candidate is passable. Max is an
        # operational score, not a claim of independent candidate probabilities.
        return torch.stack((left_score, right_score, torch.maximum(left_score, right_score)), -1)

    def forward(self, x, lengths, return_sequence=False):
        sequence = self.sequence_logits(x)
        if return_sequence:
            return sequence
        return sequence[torch.arange(len(x), device=x.device), lengths - 1]


class ConcatenatedNaturalGRU(nn.Module):
    """Same legal history, ordinary concatenated-input GRU structure ablation."""

    targets = ("left", "right", "overall")

    def __init__(self, inputs, hidden=48):
        super().__init__()
        self.encoder = nn.GRU(inputs, hidden, batch_first=True)
        self.side_head = nn.Linear(hidden, 2)

    def forward(self, x, lengths, return_sequence=False):
        history, _ = self.encoder(x)
        sides = self.side_head(history)
        sequence = torch.cat((sides, sides.max(-1, keepdim=True).values), -1)
        if return_sequence:
            return sequence
        return sequence[torch.arange(len(x), device=x.device), lengths - 1]
