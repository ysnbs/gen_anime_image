import torch
from torch import nn

from src.model import Discriminator, Generator, load_generator, weights_init


def test_generator_shape_and_range():
    G = Generator(nz=100)
    out = G(torch.randn(4, 100, 1, 1))
    assert out.shape == (4, 3, 64, 64)
    assert out.min() >= -1 and out.max() <= 1


def test_discriminator_shape():
    D = Discriminator()
    assert D(torch.randn(4, 3, 64, 64)).shape == (4,)


def test_one_training_step_runs():
    G, D = Generator(nz=16), Discriminator()
    G.apply(weights_init)
    D.apply(weights_init)
    loss_fn = nn.BCEWithLogitsLoss()
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    real = torch.rand(4, 3, 64, 64) * 2 - 1
    fake = G(torch.randn(4, 16, 1, 1))

    loss_D = loss_fn(D(real), torch.ones(4)) + loss_fn(D(fake.detach()), torch.zeros(4))
    opt_D.zero_grad()
    loss_D.backward()
    opt_D.step()

    loss_G = loss_fn(D(fake), torch.ones(4))
    opt_G.zero_grad()
    loss_G.backward()
    opt_G.step()
    assert torch.isfinite(loss_D) and torch.isfinite(loss_G)


def test_load_generator_roundtrip(tmp_path):
    G = Generator(nz=32).eval()
    path = tmp_path / "g.pth"
    torch.save({"state_dict": G.state_dict(), "nz": 32}, path)
    G2 = load_generator(path)
    z = torch.randn(2, 32, 1, 1)
    assert not G2.training
    assert torch.allclose(G(z), G2(z))
