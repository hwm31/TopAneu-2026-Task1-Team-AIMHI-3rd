"""
Lightweight STUB models — structurally correct, tiny, CPU-runnable — for wiring/sanity only.
In real training these are swapped for nnU-Net (seg) + a proper 3D CNN classifier (stage-3).
Keeping them here lets the dry-run verify shapes & the 3-stage data flow without any heavy deps.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import torch
import torch.nn as nn


def _cbr(ci, co, stride=1):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, stride=stride, padding=1, bias=False),
        nn.InstanceNorm3d(co, affine=True),
        nn.LeakyReLU(inplace=True),
    )


class TinySeg3D(nn.Module):
    """Minimal encoder-decoder (2 down / 2 up) — placeholder for an nnU-Net seg net."""
    def __init__(self, in_ch: int, out_ch: int, width: int = 8):
        super().__init__()
        self.e0 = _cbr(in_ch, width)
        self.e1 = _cbr(width, width * 2, stride=2)
        self.e2 = _cbr(width * 2, width * 4, stride=2)
        self.u1 = nn.ConvTranspose3d(width * 4, width * 2, 2, stride=2)
        self.d1 = _cbr(width * 4, width * 2)
        self.u0 = nn.ConvTranspose3d(width * 2, width, 2, stride=2)
        self.d0 = _cbr(width * 2, width)
        self.head = nn.Conv3d(width, out_ch, 1)

    def forward(self, x):
        s0 = self.e0(x)
        s1 = self.e1(s0)
        s2 = self.e2(s1)
        x = self.d1(torch.cat([self.u1(s2), s1], 1))
        x = self.d0(torch.cat([self.u0(x), s0], 1))
        return self.head(x)                     # (B, out_ch, D, H, W) logits


class TinyClassifier3D(nn.Module):
    """Encoder + global pooling + FC — placeholder for the Stage-3 classification head."""
    def __init__(self, in_ch: int, n_classes: int, width: int = 8):
        super().__init__()
        self.enc = nn.Sequential(
            _cbr(in_ch, width),
            _cbr(width, width * 2, stride=2),
            _cbr(width * 2, width * 4, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(width * 4, n_classes))

    def forward(self, x):
        return self.fc(self.pool(self.enc(x)))  # (B, n_classes) logits (multi-label)


def build_nnunet_seg(in_ch: int, out_ch: int, features=(8, 16, 32, 64)):
    """Real nnU-Net PlainConvUNet (small config). n downsamples = len(features)-1 => patch divisible by 2^(n-1)."""
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    n = len(features)
    return PlainConvUNet(
        input_channels=in_ch, n_stages=n, features_per_stage=list(features),
        conv_op=nn.Conv3d, kernel_sizes=[[3, 3, 3]] * n,
        strides=[[1, 1, 1]] + [[2, 2, 2]] * (n - 1),
        n_conv_per_stage=[2] * n, num_classes=out_ch,
        n_conv_per_stage_decoder=[2] * (n - 1), conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={"affine": True, "eps": 1e-5},
        nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True}, deep_supervision=False,
    )


def build_resenc(in_ch: int, out_ch: int,
                 features=(32, 64, 128, 256, 320, 320),
                 n_blocks=(1, 3, 4, 6, 6, 6)):
    """nnU-Net Residual-Encoder UNet (ResEnc-M-like). n downsamples = len(features)-1 => patch divisible by 2^(n-1)."""
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    from dynamic_network_architectures.building_blocks.residual import BasicBlockD
    n = len(features)
    return ResidualEncoderUNet(
        input_channels=in_ch, n_stages=n, features_per_stage=list(features),
        conv_op=nn.Conv3d, kernel_sizes=[[3, 3, 3]] * n,
        strides=[[1, 1, 1]] + [[2, 2, 2]] * (n - 1),
        n_blocks_per_stage=list(n_blocks), num_classes=out_ch,
        n_conv_per_stage_decoder=[1] * (n - 1), conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={"affine": True, "eps": 1e-5},
        nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True}, deep_supervision=False, block=BasicBlockD,
    )


class Ensemble(nn.Module):
    """Wrap N models of the same kind; forward() returns the mean logits (logit-level ensemble)."""
    def __init__(self, make_fn, n: int):
        super().__init__()
        self.members = nn.ModuleList([make_fn() for _ in range(n)])

    def forward(self, x):
        out = None
        for m in self.members:
            o = m(x)
            out = o if out is None else out + o
        return out / len(self.members)
