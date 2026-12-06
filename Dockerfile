# syntax=docker/dockerfile:1
# TerraMind Verify - API + worker image (CPU). Build from the repository root:  docker build -t terramind .
FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim AS app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    TERRAMIND_STORAGE_DIR=/data/storage TERRAMIND_MODELS_DIR=/app/models TERRAMIND_FRONTEND_DIST=/app/frontend/dist
WORKDIR /app
# rasterio's bundled GDAL links against the system expat, which the slim image does not ship.
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*
# CPU-only PyTorch wheel; the remaining geospatial stack ships manylinux wheels with GDAL/PROJ bundled.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" "torchvision>=0.17"
# Security floors (pip-audit): the PyTorch index and the base image ship older versions with known advisories.
RUN pip install --upgrade "filelock>=4.3.0" "setuptools>=84.1.0"
COPY backend/pyproject.toml backend/
COPY backend/terramind backend/terramind
RUN pip install "./backend[llm]"
COPY backend/alembic.ini backend/
COPY backend/migrations backend/migrations
COPY models/ models/
COPY --from=ui /ui/dist frontend/dist
RUN useradd --system --uid 10001 --home /app terramind && mkdir -p /data/storage && chown -R terramind /data
USER terramind
WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health').status==200 else 1)"
CMD ["sh", "-c", "alembic upgrade head && uvicorn terramind.api.main:app --host 0.0.0.0 --port 8000 --proxy-headers"]
