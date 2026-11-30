"""Trainable port of the pinned FALCON MLPs, not a new mid-level policy.

The released ONNX contains actor weights, not a critic, exploration standard
deviation or optimizer state. Warm starting here explicitly creates those anew.
The deployment masks the upper output. A new residual-upper experiment therefore
zeros only that output layer to reproduce deployment before learning begins.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lift_curtain.control.falcon_contract import (
    EXPECTED_ONNX_SHA256, OnnxReferencePolicy, POLICY_OBSERVATION_DIM,
)


def mlp(output, input_dim=POLICY_OBSERVATION_DIM):
    return nn.Sequential(nn.Linear(input_dim, 512), nn.ELU(),
                         nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128),
                         nn.ELU(), nn.Linear(128, output))


class FalconSkillActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lower_body = mlp(15)
        self.upper_body = mlp(14)
        self.log_std = nn.Parameter(torch.full((29,), -3.5))

    def forward(self, observation):
        return torch.cat((self.lower_body(observation), self.upper_body(observation)), -1)

    def distribution(self, observation):
        return torch.distributions.Normal(self(observation), self.log_std.exp().clamp(.005, .08))

    @classmethod
    def warm_start(cls, path, device, *, zero_upper=True):
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED_ONNX_SHA256:
            raise RuntimeError("Frozen FALCON ONNX identity mismatch")
        source = OnnxReferencePolicy(path)
        actor = cls()
        with torch.no_grad():
            for branch, arrays in zip((actor.lower_body, actor.upper_body), source.branches):
                for index, (weight, bias) in zip((0, 2, 4, 6), arrays):
                    branch[index].weight.copy_(torch.from_numpy(weight.copy()))
                    branch[index].bias.copy_(torch.from_numpy(bias.copy()))
        rng = np.random.default_rng(5090)
        tests = rng.normal(0, .2, (32, POLICY_OBSERVATION_DIM)).astype(np.float32)
        with torch.no_grad():
            actual = actor(torch.from_numpy(tests)).numpy()
        expected = np.concatenate([source(row[None]) for row in tests])
        error = float(np.max(np.abs(actual - expected)))
        if error > 2.e-5:
            raise RuntimeError(f"ONNX/Torch actor parity failed: {error}")
        # Preserve the pretrained features, but match the deployed zero residual.
        if zero_upper:
            with torch.no_grad():
                actor.upper_body[-1].weight.zero_()
                actor.upper_body[-1].bias.zero_()
        return actor.to(device), dict(raw_two_branch_max_abs_error=error,
            checked_observations=32, original_optimizer_restored=False,
            original_critic_restored=False, upper_output="zero initialized to match deployed mask" if zero_upper else
            "Original official residual upper actor preserved; bounded by new task protections",
            architecture="Original separate 575-512-256-128-15/14 ELU MLPs")


def frozen_copy(actor):
    model = copy.deepcopy(actor).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def bounded_actor_step(actor, optimizer, observations, old_mean, old_std, *, enforce=True):
    """Reject an oversized PPO step before it controls the next native rollout."""
    before = {k: v.detach().clone() for k, v in actor.state_dict().items()} if enforce else None
    optimizer_before = copy.deepcopy(optimizer.state_dict()) if enforce else None
    optimizer.step()
    with torch.no_grad():
        old = torch.distributions.Normal(old_mean, old_std)
        proposed = float(torch.distributions.kl_divergence(old, actor.distribution(observations)).sum(-1).mean())
    rejected = enforce and (not np.isfinite(proposed) or proposed > .02)
    if rejected:
        actor.load_state_dict(before)
        optimizer.load_state_dict(optimizer_before)
    with torch.no_grad():
        retained = float(torch.distributions.kl_divergence(old, actor.distribution(observations)).sum(-1).mean())
    return rejected, proposed, retained


def freeze_locomotion_actor(actor, frozen_actor):
    """Restore the deployed lower actor bitwise and expose only arm residuals."""
    actor.lower_body.load_state_dict(frozen_actor.lower_body.state_dict())
    with torch.no_grad():
        actor.log_std.copy_(frozen_actor.log_std)
    for parameter in actor.lower_body.parameters():
        parameter.requires_grad_(False)
    actor.log_std.requires_grad_(False)
    return tuple(actor.upper_body.parameters())


def expand_condition_input(actor, extra_dim):
    """Append zero-initialized visual command inputs, preserving old outputs."""
    if not extra_dim:return
    for branch in (actor.lower_body,actor.upper_body):
        old=branch[0]
        new=nn.Linear(old.in_features+extra_dim,old.out_features).to(old.weight.device)
        with torch.no_grad():
            new.weight.zero_();new.weight[:,:old.in_features].copy_(old.weight);new.bias.copy_(old.bias)
        branch[0]=new


def candidate_offset(width, swept_width, margin):
    """Visible opening coordinates; not a passability label or step count."""
    if min(width, swept_width, margin) < 0 or width <= swept_width + 2 * margin:
        raise ValueError("GEOMETRICALLY_INFEASIBLE_CANDIDATE")
    return (width - swept_width) / 2 - margin
