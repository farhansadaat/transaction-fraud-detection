# Scoring API image: runtime dependencies only (no MLflow, SHAP, or plotting libs).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp: OpenMP runtime LightGBM needs; curl: container health check.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-lock.txt pyproject.toml README.md ./
COPY src ./src
# Constrain to the exact versions the model was trained and tested with.
RUN pip install --constraint requirements-lock.txt .

RUN useradd --create-home --uid 1000 app
USER app

# The trained bundle is mounted here by docker-compose (never baked into the image).
ENV FRAUD_MODEL_DIR=/app/artifacts/model
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "fraud.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
