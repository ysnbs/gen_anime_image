"""Download anime faces from Hugging Face and save them as PNG files."""

import shutil
from pathlib import Path

import yaml
from datasets import load_dataset

OUT_DIR = Path("data/prepared/images")  # ImageFolder needs one sub-folder ("images" = 1 class)


def main():
    params = yaml.safe_load(Path("params.yaml").read_text())["data"]
    max_images, size = params["max_images"], params["img_size"]

    shutil.rmtree(OUT_DIR, ignore_errors=True)
    OUT_DIR.mkdir(parents=True)

    # streaming=True: images are fetched one by one, so we only download what we keep
    ds = load_dataset("huggan/anime-faces", split="train", streaming=True)
    for i, row in enumerate(ds):
        if max_images and i >= max_images:
            break
        img = row["image"].convert("RGB").resize((size, size))
        img.save(OUT_DIR / f"{i:06d}.png")

    print(f"Saved {len(list(OUT_DIR.glob('*.png')))} images to {OUT_DIR}")


if __name__ == "__main__":
    main()
