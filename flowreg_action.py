"""Keep the register endpoint and its own spatial read aligned across GRPO chunks."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FlowAction:
    """An internal decoder input, never an additional token or sampled action."""

    registers: torch.Tensor
    patch_map: torch.Tensor
    patch_prior: torch.Tensor
    focus_gate: torch.Tensor

    @classmethod
    def from_spatial(cls, registers, spatial):
        if not spatial or not {"patch_map", "patch_prior", "focus_gate"}.issubset(spatial):
            raise ValueError("Missing trajectory-specific spatial read")
        return cls(registers, spatial["patch_map"], spatial["patch_prior"], spatial["focus_gate"].reshape(-1))

    def __post_init__(self):
        if (self.registers.ndim != 3 or self.patch_map.ndim != 2
                or self.patch_prior.shape != self.patch_map.shape
                or self.registers.size(0) != self.patch_map.size(0)
                or self.focus_gate.shape != (self.registers.size(0),)):
            raise ValueError("Misaligned registers, patch map or gate")

    @property
    def shape(self):
        return self.registers.shape

    def __getitem__(self, rows):
        return FlowAction(self.registers[rows], self.patch_map[rows], self.patch_prior[rows], self.focus_gate[rows])

    def detach(self):
        return FlowAction(self.registers.detach(), self.patch_map.detach(), self.patch_prior.detach(),
                          self.focus_gate.detach())

    def to(self, device):
        return FlowAction(self.registers.to(device), self.patch_map.to(device), self.patch_prior.to(device),
                          self.focus_gate.to(device))


def cat_actions(rows):
    """Preserve the original Tensor path for checkpoints without a decoder read."""
    if all(torch.is_tensor(row) for row in rows):
        return torch.cat(rows, dim=0)
    if not all(isinstance(row, FlowAction) for row in rows):
        raise ValueError("Cannot mix register-only and spatial actions")
    # Packed image rows are left-aligned even for left-padded prompts. A smaller
    # recomputation chunk may have a different maximum number of visual tokens.
    width = max(row.patch_map.size(1) for row in rows)
    return FlowAction(
        torch.cat([row.registers for row in rows]),
        torch.cat([F.pad(row.patch_map, (0, width - row.patch_map.size(1))) for row in rows]),
        torch.cat([F.pad(row.patch_prior, (0, width - row.patch_prior.size(1))) for row in rows]),
        torch.cat([row.focus_gate for row in rows]),
    )
