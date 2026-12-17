# MLflow UI image, pinned to the version used for training.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements-lock.txt /tmp/
RUN pip install --constraint /tmp/requirements-lock.txt mlflow
EXPOSE 5000
