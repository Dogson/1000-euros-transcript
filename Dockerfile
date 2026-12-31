FROM python:3.12-slim

ENV HOME=/cache \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m pip install .

RUN mkdir -p /app/config /app/logs /app/output /cache

ENTRYPOINT ["mille-euros-transcript"]
CMD ["--config", "/app/config/config.json"]
