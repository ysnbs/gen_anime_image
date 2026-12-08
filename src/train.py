"""Train the DCGAN: D learns to tell real from fake, G learns to fool D."""

import os
from pathlib import Path

import mlflow
import torch
import yaml
from dvclive import Live
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid

from src.model import Discriminator, Generator, weights_init


def main():
    params = yaml.safe_load(Path("params.yaml").read_text())["train"]
    torch.manual_seed(params["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nz = params["nz"]

    # Images scaled to [-1, 1] to match the Tanh output of the generator
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    data = datasets.ImageFolder("data/prepared", transform=tf)
    loader = DataLoader(data, batch_size=params["batch_size"], shuffle=True, drop_last=True)

    G, D = Generator(nz).to(device), Discriminator().to(device)
    G.apply(weights_init)
    D.apply(weights_init)
    loss_fn = nn.BCEWithLogitsLoss()
    betas = (params["beta1"], 0.999)
    opt_G = torch.optim.Adam(G.parameters(), lr=params["lr"], betas=betas)
    opt_D = torch.optim.Adam(D.parameters(), lr=params["lr"], betas=betas)

    # Same noise every epoch, so the image grids show how G improves over time
    fixed_noise = torch.randn(64, nz, 1, 1, device=device)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("anime-gan")

    with Live(dir="dvclive", dvcyaml=False) as live, mlflow.start_run():
        mlflow.log_params(params)
        for epoch in range(params["epochs"]):
            sum_G = sum_D = 0.0
            for real, _ in loader:
                real = real.to(device)
                b = real.size(0)
                fake = G(torch.randn(b, nz, 1, 1, device=device))

                # 1) Discriminator step: real -> 0.9 (label smoothing), fake -> 0.
                #    fake.detach() so this step does not update G.
                loss_D = loss_fn(D(real), torch.full((b,), 0.9, device=device)) + loss_fn(
                    D(fake.detach()), torch.zeros(b, device=device)
                )
                opt_D.zero_grad()
                loss_D.backward()
                opt_D.step()

                # 2) Generator step: G wants D to say "real" (1) on its fakes.
                loss_G = loss_fn(D(fake), torch.ones(b, device=device))
                opt_G.zero_grad()
                loss_G.backward()
                opt_G.step()

                sum_G += loss_G.item()
                sum_D += loss_D.item()

            metrics = {"loss_G": sum_G / len(loader), "loss_D": sum_D / len(loader)}
            print(f"epoch {epoch + 1}/{params['epochs']}  {metrics}")
            for name, value in metrics.items():
                live.log_metric(name, value)
            mlflow.log_metrics(metrics, step=epoch)

            # Image grid of the fixed noise, converted from [-1, 1] to [0, 1]
            G.eval()
            with torch.no_grad():
                grid = make_grid(G(fixed_noise).cpu(), nrow=8, normalize=True, value_range=(-1, 1))
            G.train()
            image = transforms.ToPILImage()(grid)
            live.log_image("samples.png", image)
            live.next_step()

        Path("models").mkdir(exist_ok=True)
        torch.save({"state_dict": G.state_dict(), "nz": nz}, "models/generator.pth")
        torch.save(D.state_dict(), "models/discriminator.pth")
        mlflow.log_image(image, "final_grid.png")  # last grid as an MLflow artifact


if __name__ == "__main__":
    main()
