"""Core V4: one obstacle probability, existing causal encoders, small heads.

R1 is shared-hand/body-action GRU + L/R/body concatenation and the existing
128-wide fusion MLP. R2-M adds the existing phase/plan memory, R2-P adds
response supervision, and R2 adds both. Single-hand controls keep the same
body and known action inputs. They are selected fairly on Validation only.
"""
import torch
from torch import nn
import torch.nn.functional as F

from sim5090_core_models import CorePhaseMemory, SequenceControl
from sim5090_predictive_memory import reflection_signs

MAIN_METHODS = ("MLP-S", "MLP-H", "Causal-TCN", "R1", "R2-M", "R2-P", "R2")
ABLATIONS = ("R1_LEFT_ONLY", "R1_RIGHT_ONLY", "R1_BOTH_CONCAT",
             "R1_BOTH_NO_BODY", "R2_NORMAL_RESPONSE_RESIDUAL", "R2_NO_ACTION")
METHODS = MAIN_METHODS + ABLATIONS
HORIZONS = (.1, .25, .5)
REGIONS = ("left", "right", "body")


def response_layout(names, groups):
    """Same physical response channels as Core V1; ordered L/R/body."""
    prefixes = ("tracking_error/", "effort/", "body/imu_",
                "body/projected_gravity_", "body/ankle_fk_height",
                "left/velocity/", "right/velocity/", "left/delta/", "right/delta/")
    return {region: [i for i, (name, group) in enumerate(zip(names, groups))
                     if group == region and name.startswith(prefixes)]
            for region in REGIONS}


class BinaryResponseHeads(nn.Module):
    def __init__(self, condition_size, layout, prediction=False, residual_size=0):
        super().__init__()
        self.layout = layout
        self.residual_size = residual_size
        self.trav = nn.Linear(128 + residual_size, 1)
        self.response_heads = nn.ModuleDict()
        if prediction:
            if any(not layout[r] for r in REGIONS):
                raise ValueError("Response supervision requires L/R/body response channels")
            for region in REGIONS:
                self.response_heads[region] = nn.Sequential(
                    nn.Linear(128 + condition_size, 64), nn.ReLU(),
                    nn.Linear(64, len(HORIZONS) * len(layout[region])))

    def forward(self, h, condition, residual=None):
        if self.residual_size:
            if residual is None or residual.shape != (*h.shape[:2], self.residual_size):
                raise ValueError("Causal normal-response residual features required")
            classification = torch.cat((h, residual), -1)
        else:
            classification = h
        logit = self.trav(classification).squeeze(-1)
        out = dict(logit=logit, p_trav=logit.sigmoid(), representation=h)
        if self.response_heads:
            z = torch.cat((h, condition), -1)
            for region, head in self.response_heads.items():
                out["response_" + region] = head(z).reshape(*h.shape[:2], 3, -1)
            out["response"] = torch.cat([out["response_" + r] for r in REGIONS], -1)
        return out


class CoreV4Memory(CorePhaseMemory):
    """Reuse Core/Phase encoders and attention, remove the four-state head."""
    def __init__(self, names, groups, mean, std, memory=False, prediction=False,
                 input_mode="shared", residual=False, sample_dt=.05):
        layout = response_layout(names, groups)
        fields = [i for r in REGIONS for i in layout[r]]
        super().__init__(names, groups, mean, std, memory, False, fields, sample_dt)
        # The inherited fusion is exactly cat(L,R,body) -> Linear(192,128)
        # -> ReLU. No differences/products or additional fusion stack.
        if self.fusion[0].in_features != 192 or self.fusion[0].out_features != 128:
            raise ValueError("Inherited simple concatenation fusion changed")
        del self.joint_head
        self.plan_response = None
        self.response_indices = torch.tensor(fields, dtype=torch.long)
        self.use_prediction = prediction
        self.input_mode = input_mode
        self.heads = BinaryResponseHeads(len(self.condition_indices), layout,
                                         prediction, 18 if residual else 0)
        keep = torch.ones(len(names), dtype=torch.bool)
        removed = {"left": ("right",), "right": ("left",), "no_body": ("body",), "no_action": ("action",)}
        for i, (name, group) in enumerate(zip(names, groups)):
            if group in removed.get(input_mode, ()) and not name.startswith(("v5_phase/", "observation/")):
                keep[i] = False
            if input_mode == "no_action" and (name.startswith(("target/", "tracking_error/")) or "/reference_progress/" in name):
                # q plus tracking_error reconstructs q_cmd. Remove these
                # derived command channels as well as explicit action plans.
                keep[i] = False
        self.register_buffer("input_keep", keep)
        if input_mode == "concat":
            # Plain full-input GRU is the no-sharing comparison; no extra stack.
            del self.arm
            del self.body_action
            del self.fusion
            self.concat_gru = nn.GRU(len(names) + 2, 128, batch_first=True)

    def mask_inputs(self, x):
        return torch.where(self.input_keep, x, self.mean / self.reflection)

    def encode(self, x, state=None, mask=None):
        x = self.mask_inputs(x)
        if self.input_mode != "concat":
            return super().encode(x, state, mask)
        z = ((x * self.reflection - self.mean) / self.std).clamp(-10, 10)
        timing = z.new_ones((*z.shape[:2], 2))
        timing[..., 0] = self.sample_dt
        if mask is not None:
            timing[..., 1] = mask
        h, hidden = self.concat_gru(torch.cat((z, timing), -1), (state or {}).get("concat"))
        return h, {"concat": hidden}

    def forward(self, x, lengths, residual=None):
        if x.ndim != 3 or x.shape[-1] != self.channels or len(lengths) != len(x):
            raise ValueError("Expected [B,T,C] and one valid length per history")
        if (lengths <= 0).any() or (lengths > x.shape[1]).any():
            raise ValueError("Invalid causal lengths")
        mask = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        h, _ = self.encode(x, mask=mask)
        e = self.mask_inputs(x).index_select(-1, self.condition_indices)
        if self.stage_memory is not None:
            h = self.stage_memory(h, e, mask)
        out = self.heads(h, e, residual)
        out["valid"] = mask
        out["final_p_trav"] = out["p_trav"][torch.arange(len(x), device=x.device), lengths - 1]
        return out

    def step(self, x, state=None, residual=None):
        if x.ndim == 2:
            x = x[:, None]
        if x.shape[1] != 1:
            raise ValueError("One valid frame per streaming step")
        h, new = self.encode(x, state)
        e = self.mask_inputs(x).index_select(-1, self.condition_indices)
        if self.stage_memory is not None:
            h, new["stage_memory"] = self.stage_memory.step(h, e, (state or {}).get("stage_memory"))
        return self.heads(h, e, residual), new


class BinarySequenceControl(SequenceControl):
    """Existing MLP/TCN baseline encoders; only the output head becomes binary."""
    def __init__(self, method, names, groups, mean, std):
        super().__init__(method, len(names))
        self.method = method
        del self.head
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())
        self.register_buffer("reflection", reflection_signs(names, groups))
        self.trav = nn.Linear(128, 1)

    def forward(self, x, lengths, residual=None):
        if x.ndim != 3 or len(lengths) != len(x) or (lengths <= 0).any() or (lengths > x.shape[1]).any():
            raise ValueError("Invalid causal batch")
        z = ((x * self.reflection - self.mean) / self.std).clamp(-10, 10)
        if self.method == "MLP-H":
            valid = torch.ones_like(z[..., :1])
            z = torch.cat((z, valid), -1)
            z = F.pad(z, (0, 0, self.history_frames - 1, 0)).unfold(1, self.history_frames, 1)
            z = z.transpose(-1, -2).flatten(-2)
        if self.method in ("MLP-S", "MLP-H"):
            h = self.mlp(z)
        else:
            z = self.inp(z.transpose(1, 2))
            for conv in self.blocks:
                z = F.relu(z + conv(F.pad(z, (2 * conv.dilation[0], 0))))
            h = z.transpose(1, 2)
        logit = self.trav(h).squeeze(-1)
        valid = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        p = logit.sigmoid()
        return dict(logit=logit, p_trav=p, representation=h, valid=valid,
                    final_p_trav=p[torch.arange(len(x), device=x.device), lengths - 1])


def make_model(method, names, groups, mean, std, response=None):
    if method not in METHODS:
        raise ValueError("Unknown Core V4 method: " + method)
    if method in ("MLP-S", "MLP-H", "Causal-TCN"):
        if response:
            raise ValueError("Response-only mode requires an R1/R2 encoder")
        return BinarySequenceControl(method, names, groups, mean, std)
    modes = {"R1_LEFT_ONLY": "left", "R1_RIGHT_ONLY": "right",
             "R1_BOTH_NO_BODY": "no_body", "R1_BOTH_CONCAT": "concat", "R2_NO_ACTION": "no_action"}
    prediction = method in ("R2-P", "R2", "R2_NORMAL_RESPONSE_RESIDUAL", "R2_NO_ACTION") if response is None else response
    return CoreV4Memory(names, groups, mean, std,
                        memory=method in ("R2-M", "R2", "R2_NORMAL_RESPONSE_RESIDUAL", "R2_NO_ACTION"),
                        prediction=prediction, input_mode=modes.get(method, "shared"),
                        residual=method == "R2_NORMAL_RESPONSE_RESIDUAL")
