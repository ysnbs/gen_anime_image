# Small inference image: only what the web app needs (no DVC / MLflow / training deps).
FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch is much smaller than the CUDA build and is enough to generate 64x64 images.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir fastapi "uvicorn[standard]" pillow pyyaml

COPY src/ src/
COPY app/ app/
COPY models/generator.pth models/generator.pth

ENV MODEL_PATH=models/generator.pth
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
