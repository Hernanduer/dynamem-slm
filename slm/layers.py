"""What the model (`slm.model`) and its memory (`slm.memory`) are both built of: the RMS norm, and `wide`, the rule that a
softmax or a gate's loss is taken in at least 32 bits."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, x.shape[-1:], self.w, 1e-6)


def wide(t):
    """t in at least 32 bits: a softmax or a gate's loss is not taken in 16."""
    return t.to(torch.promote_types(t.dtype, torch.float32))
