"""A small residual 3D U-Net. Small enough to ship its weights inside the package."""

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, inp: int, out: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(inp, out, 3, padding=1), nn.InstanceNorm3d(out, affine=True), nn.SiLU(),
            nn.Conv3d(out, out, 3, padding=1), nn.InstanceNorm3d(out, affine=True),
        )  # fmt: skip
        self.skip = nn.Conv3d(inp, out, 1) if inp != out else nn.Identity()

    def forward(self, x):
        return nn.functional.silu(self.body(x) + self.skip(x))


class SmallUNet(nn.Module):
    def __init__(self, inp: int = 1, out: int = 3, width: int = 12):
        super().__init__()
        w = [width, width * 2, width * 4]
        self.down = nn.ModuleList([Block(inp, w[0]), Block(w[0], w[1]), Block(w[1], w[2])])
        self.pool = nn.MaxPool3d(2)
        self.up = nn.ModuleList(
            [nn.ConvTranspose3d(w[2], w[1], 2, 2), nn.ConvTranspose3d(w[1], w[0], 2, 2)]
        )
        self.merge = nn.ModuleList([Block(w[1] * 2, w[1]), Block(w[0] * 2, w[0])])
        self.head = nn.Conv3d(w[0], out, 1)

    def forward(self, x):
        a = self.down[0](x)
        b = self.down[1](self.pool(a))
        c = self.down[2](self.pool(b))
        b = self.merge[0](torch.cat([self.up[0](c), b], 1))
        a = self.merge[1](torch.cat([self.up[1](b), a], 1))
        return self.head(a)
