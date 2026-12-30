FROM python:3.12-slim AS runtime-api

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


FROM runtime-api AS runtime-local

RUN apt-get update \
    && apt-get install --yes --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        torch \
    && python -m pip install ".[local]"


FROM runtime-api AS runtime
