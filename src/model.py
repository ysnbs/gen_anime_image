"""DCGAN models: a Generator (noise -> image) and a Discriminator (image -> real/fake score)."""

import torch
from torch import nn


class Generator(nn.Module):
    """Turns a noise vector z of shape (B, nz, 1, 1) into a 64x64 RGB image in [-1, 1].

    Each ConvTranspose2d doubles the spatial size: 1 -> 4 -> 8 -> 16 -> 32 -> 64.
    """

    def __init__(self, nz=100):
        super().__init__()
        self.nz = nz
        self.net = nn.Sequential(
            nn.ConvTranspose2d(nz, 512, 4, 1, 0, bias=False),  # 4x4
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),  # 8x8
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),  # 16x16
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),  # 32x32
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),  # 64x64
            nn.Tanh(),  # pixels in [-1, 1], same range as the normalized training images
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """Takes a (B, 3, 64, 64) image and returns one raw logit per image (B,).

    High logit = "looks real". No sigmoid here: BCEWithLogitsLoss applies it (more stable).
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1, bias=False),  # 32x32
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),  # 16x16
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),  # 8x8
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),  # 4x4
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(512, 1, 4, 1, 0, bias=False),  # 1x1 -> a single score
        )

    def forward(self, x):
        return self.net(x).view(-1)


def weights_init(m):
    """DCGAN paper init: conv weights ~ N(0, 0.02), BatchNorm weights ~ N(1, 0.02)."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def load_generator(path, device="cpu"):
    """Load a generator saved as {"state_dict": ..., "nz": int} and put it in eval mode."""
    ckpt = torch.load(path, map_location=device)
    G = Generator(nz=ckpt["nz"]).to(device)
    G.load_state_dict(ckpt["state_dict"])
    return G.eval()
