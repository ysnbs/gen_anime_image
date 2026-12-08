"""Evaluate the trained GAN: discriminator accuracy, FID score and a grid of samples."""

import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import datasets, transforms
from torchvision.utils import save_image

from src.model import Discriminator, load_generator


def main():
    params = yaml.safe_load(Path("params.yaml").read_text())
    n = params["evaluate"]["n_samples"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(params["train"]["seed"])

    G = load_generator("models/generator.pth", device)
    D = Discriminator().to(device)
    D.load_state_dict(torch.load("models/discriminator.pth", map_location=device))
    # D keeps BatchNorm in train mode (batch statistics): during training it only ever saw
    # all-real or all-fake batches, so its running averages do not describe either kind well.
    D.train()

    # n real images (in [-1, 1]) and n fake images
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    data = datasets.ImageFolder("data/prepared", transform=tf)
    idx = torch.randperm(len(data))[:n].tolist()
    real = torch.cat([x for x, _ in DataLoader(Subset(data, idx), batch_size=100)]).to(device)
    with torch.no_grad():
        fake = torch.cat([G(torch.randn(100, G.nz, 1, 1, device=device)) for _ in range(0, n, 100)])
        fake = fake[: len(real)]

        # D accuracy: a logit > 0 means "real"
        d_real_acc = (D(real) > 0).float().mean().item()
        d_fake_acc = (D(fake) < 0).float().mean().item()

    metrics = {"d_real_acc": round(d_real_acc, 4), "d_fake_acc": round(d_fake_acc, 4)}

    # FID compares Inception features of real vs fake images (lower = more realistic)
    if params["evaluate"]["compute_fid"]:
        fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
        for i in range(0, len(real), 100):  # normalize=True -> expects floats in [0, 1]
            fid.update((real[i : i + 100] + 1) / 2, real=True)
            fid.update((fake[i : i + 100] + 1) / 2, real=False)
        metrics["fid"] = round(fid.compute().item(), 4)

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(metrics)

    # 8x8 grid of samples with a fixed seed
    torch.manual_seed(0)
    with torch.no_grad():
        samples = G(torch.randn(64, G.nz, 1, 1, device=device))
    Path("reports").mkdir(exist_ok=True)
    save_image(samples, "reports/samples.png", nrow=8, normalize=True, value_range=(-1, 1))


if __name__ == "__main__":
    main()
