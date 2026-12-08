# Anime Face GAN — an end-to-end MLOps project

A **DCGAN** written in PyTorch that generates 64x64 anime faces from random noise, wrapped in a small but complete MLOps workflow: versioned data and models with **DVC**, experiment tracking with **DVCLive** and **MLflow**, training on a **self-hosted GPU runner**, automatic metrics reports on pull requests, and **Docker** deployment of a **FastAPI** web app.

The goal is not state-of-the-art images: it is to show, with short and readable code, how a model goes from `git push` to a running app.

## How it works

```mermaid
flowchart LR
    A[git push<br/>branch train] --> B[CI: ruff + pytest<br/>ubuntu-latest]
    B --> C[GPU training<br/>self-hosted runner<br/>dvc repro]
    C --> D[dvc push model<br/>commit metrics.json]
    D --> E[Pull request<br/>train -> main]
    E --> F[Bot comment<br/>dvc metrics diff + samples]
    F --> G[Merge to main]
    G --> H[CD: docker build + run<br/>health check]
```

| Workflow | Trigger | Runs on | What it does |
|---|---|---|---|
| [`train.yml`](.github/workflows/train.yml) | push to `train` | ubuntu + self-hosted GPU | lint, tests, `dvc repro`, `dvc push`, commits `dvc.lock` / `metrics.json` / `reports/samples.png` |
| [`pr-compare.yml`](.github/workflows/pr-compare.yml) | PR to `main` | ubuntu | tests + one PR comment with `dvc metrics diff` / `dvc params diff` and the sample grid |
| [`cd.yml`](.github/workflows/cd.yml) | push to `main` | self-hosted GPU | `dvc pull` the model, `docker build`, restart the `anime-studio` container, `curl /health` |

## Concepts showcased

- **GAN (DCGAN)** — a generator and a discriminator trained against each other (`src/model.py`, `src/train.py`).
- **DVC pipelines** — `dvc.yaml` describes `prepare -> train -> evaluate`; `dvc repro` only reruns what changed. Hyperparameters live in `params.yaml`.
- **DVC remote** — the trained model is stored outside git (a local folder `C:/dvc-storage` on the runner machine), git only keeps its hash in `dvc.lock`.
- **DVCLive + MLflow** — losses and metrics are logged during training; browse runs with `mlflow ui`.
- **CI / CT / CD with GitHub Actions** — tests on every push, training on a real GPU, a metrics report on every PR, deployment on every merge.
- **FastAPI + Docker** — a small web app serving generated faces, shipped as a slim CPU-only image.
- **Code quality** — `ruff` and `pytest` via `pre-commit`.

## Project structure

```text
.
├── .github/workflows/   # train.yml, pr-compare.yml, cd.yml
├── app/                 # FastAPI app (main.py) + static UI
├── src/                 # prepare.py, model.py, train.py, evaluate.py
├── tests/               # pytest (fast tests + a Playwright UI test marked "ui")
├── reports/samples.png  # sample grid from the last training
├── dvc.yaml / dvc.lock  # pipeline definition / exact versions of each output
├── params.yaml          # hyperparameters
├── metrics.json         # evaluation metrics (compared in PRs)
└── Dockerfile           # inference image
```

## Quickstart

```bash
# 1. Install (Python 3.12+)
pip install -r requirements-dev.txt
pre-commit install            # optional: run ruff + tests before each commit

# 2. Run the pipeline: download data -> train -> evaluate
dvc repro

# 3. Look at the experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000

# 4. Generate faces in the browser
uvicorn app.main:app --port 8000   # http://localhost:8000
```

Or with Docker (needs `models/generator.pth`, e.g. after `dvc repro` or `dvc pull`):

```bash
docker build -t gen-anime-image .
docker run -p 8000:8000 gen-anime-image
```

Run the tests with `pytest -m "not ui"` (fast) or `pytest` (includes the Playwright UI test).

## Self-hosted GPU runner setup

Training and deployment run on your own Windows PC with an NVIDIA GPU.

1. On GitHub: **Settings → Actions → Runners → New self-hosted runner**, choose **Windows** and follow the download commands.
2. Configure it with the `gpu` label (`self-hosted` is added automatically):

   ```powershell
   ./config.cmd --url https://github.com/<you>/<repo> --token <TOKEN> --labels gpu
   ```

3. Start it with `./run.cmd`, or install it as a Windows service when `config.cmd` asks.

The runner machine must already have:

- Python with the project dependencies (`pip install -r requirements.txt`, CUDA build of PyTorch) — the workflows do not create virtual environments.
- **Git for Windows** (the workflows use Git Bash as shell).
- **Docker Desktop** running (for the CD workflow).
- The DVC remote folder: `mkdir C:\dvc-storage`.

Also enable **Settings → Actions → General → Workflow permissions → Read and write permissions**, so the training job can push the metrics commit and the PR workflow can comment.

> [!NOTE]
> The self-hosted runner executes code from your repository on your machine. Keep the repository private, or do not allow workflows from forks.

## Results

<!-- Updated automatically by the training workflow -->
![Generated anime faces](reports/samples.png)

| Metric | Value |
|---|---|
| FID (lower is better) | see [`metrics.json`](metrics.json) |
