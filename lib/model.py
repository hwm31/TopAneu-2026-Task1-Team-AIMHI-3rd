"""
Compact 3D ResNet classifier for Stage-3 (multi-label aneurysm location).
Sized for a small dataset (~98 cases): ~4 stages, GroupNorm, dropout, global average pool.
Input (B,3,64,64,64) -> logits (B, n_classes).
"""
import torch
import torch.nn as nn


def _gn(c):
    return nn.GroupNorm(min(8, c), c)


class ResBlock3D(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.n1 = _gn(cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.n2 = _gn(cout)
        self.act = nn.LeakyReLU(inplace=True)
        self.skip = (nn.Sequential(nn.Conv3d(cin, cout, 1, stride=stride, bias=False), _gn(cout))
                     if (stride != 1 or cin != cout) else nn.Identity())

    def forward(self, x):
        r = self.skip(x)
        x = self.act(self.n1(self.conv1(x)))
        x = self.n2(self.conv2(x))
        return self.act(x + r)


class GeMPool3d(nn.Module):
    """Generalized-mean pooling: (mean(x^p))^(1/p). p=1 -> avg, p->inf -> max. Learnable p."""
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps

    def forward(self, x):
        x = x.clamp(min=self.eps).pow(self.p)
        x = torch.nn.functional.adaptive_avg_pool3d(x, 1)
        return x.pow(1.0 / self.p)


class Classifier3D(nn.Module):
    def __init__(self, in_ch=3, n_classes=51, widths=(16, 32, 64, 128, 256), dropout=0.3, pool="avg"):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(in_ch, widths[0], 3, padding=1, bias=False),
                                  _gn(widths[0]), nn.LeakyReLU(inplace=True))
        blocks = []
        for i in range(1, len(widths)):
            blocks.append(ResBlock3D(widths[i - 1], widths[i], stride=2))
        self.blocks = nn.Sequential(*blocks)
        # GAP dilutes a small focal aneurysm (~1 of 4^3 final cells) by ~64x. max/GeM preserve the peak.
        self.pool = {"avg": nn.AdaptiveAvgPool3d(1), "max": nn.AdaptiveMaxPool3d(1),
                     "gem": GeMPool3d()}[pool]
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(widths[-1], n_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.drop(x))            # logits (B, n_classes)


def build(n_classes=51, in_ch=3, pool="avg"):
    return Classifier3D(in_ch=in_ch, n_classes=n_classes, pool=pool)


class UNet3D(nn.Module):
    """Compact 3D U-Net for candidate-patch aneurysm SEGMENTATION (in_ch -> 1 logit/voxel).
    ~1.5M params; small enough to co-locate with the Stage-2 DDP training."""
    def __init__(self, in_ch=3, base=16, depth=4):
        super().__init__()
        ch = [base * (2 ** i) for i in range(depth)]          # 16,32,64,128
        def block(cin, cout):
            return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1, bias=False), _gn(cout), nn.LeakyReLU(inplace=True),
                                 nn.Conv3d(cout, cout, 3, padding=1, bias=False), _gn(cout), nn.LeakyReLU(inplace=True))
        self.enc = nn.ModuleList(); prev = in_ch
        for c in ch:
            self.enc.append(block(prev, c)); prev = c
        self.pool = nn.MaxPool3d(2)
        self.up = nn.ModuleList(); self.dec = nn.ModuleList()
        for i in range(depth - 1, 0, -1):
            self.up.append(nn.ConvTranspose3d(ch[i], ch[i - 1], 2, stride=2))
            self.dec.append(block(ch[i - 1] * 2, ch[i - 1]))
        self.head = nn.Conv3d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.enc) - 1:
                skips.append(x); x = self.pool(x)
        for u, d, s in zip(self.up, self.dec, reversed(skips)):
            x = u(x); x = torch.cat([x, s], 1); x = d(x)
        return self.head(x)                                    # (B,1,D,H,W) logits


def build_unet(in_ch=3):
    return UNet3D(in_ch=in_ch)
