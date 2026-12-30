from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

import requests

DOWNLOAD_CHUNK_SIZE_BYTES = 1024 * 1024
PROGRESS_LOG_INTERVAL_BYTES = 100 * 1024 * 1024


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    filename: str
    size_bytes: int


MODEL_SPECS: dict[str, ModelSpec] = {
    "parakeet-ultra": ModelSpec(
        name="parakeet-ultra",
        repo_id="handy-computer/parakeet-ultra-gguf",
        filename="parakeet-ultra-Q8_0.gguf",
        size_bytes=740_363_168,
    ),
    "cohere-transcribe-2.0-nano": ModelSpec(
        name="cohere-transcribe-2.0-nano",
        repo_id="handy-computer/cohere-transcribe-2.0-nano-gguf",
        filename="cohere-transcribe-2.0-nano-Q8_0.gguf",
        size_bytes=527_797_280,
    ),
    "cohere-transcribe-2.0": ModelSpec(
        name="cohere-transcribe-2.0",
        repo_id="handy-computer/cohere-transcribe-2.0-gguf",
        filename="cohere-transcribe-2.0-Q8_0.gguf",
        size_bytes=2_352_361_856,
    ),
}
DEFAULT_MODEL_NAMES = ("cohere-transcribe-2.0-nano", "cohere-transcribe-2.0")


def get_model_spec(name: str) -> ModelSpec:
    try:
        return MODEL_SPECS[name]
    except KeyError as exc:
        available = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unknown model name: {name}. Available models: {available}.") from exc


def download_model(
    name: str,
    dest_dir: Path,
    *,
    force: bool = False,
    timeout_seconds: int = 60,
) -> Path:
    spec = get_model_spec(name)
    destination_dir = Path(dest_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    target_path = destination_dir / spec.filename

    if (
        not force
        and target_path.is_file()
        and target_path.stat().st_size == spec.size_bytes
    ):
        logging.info("Model %s is already downloaded at %s.", name, target_path)
        return target_path

    url = f"https://huggingface.co/{spec.repo_id}/resolve/main/{spec.filename}"
    temporary_path: Path | None = None

    try:
        logging.info("Downloading model %s from %s.", name, url)
        with requests.get(url, stream=True, timeout=timeout_seconds) as response:
            response.raise_for_status()

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination_dir,
                prefix=f".{spec.filename}.",
                suffix=".part",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                downloaded_bytes = 0
                next_progress_log = PROGRESS_LOG_INTERVAL_BYTES

                for chunk in response.iter_content(
                    chunk_size=DOWNLOAD_CHUNK_SIZE_BYTES
                ):
                    if not chunk:
                        continue

                    temporary_file.write(chunk)
                    downloaded_bytes += len(chunk)

                    if downloaded_bytes >= next_progress_log:
                        logging.info(
                            "Downloading %s: %d / %d MB.",
                            name,
                            downloaded_bytes // (1024 * 1024),
                            spec.size_bytes // (1024 * 1024),
                        )
                        next_progress_log += PROGRESS_LOG_INTERVAL_BYTES

        actual_size = temporary_path.stat().st_size
        if actual_size != spec.size_bytes:
            raise ValueError(
                f"Downloaded model {name} has {actual_size} bytes; expected "
                f"{spec.size_bytes} bytes. The file may be incomplete or the model "
                "changed upstream."
            )

        temporary_path.replace(target_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    logging.info("Downloaded model %s to %s.", name, target_path)

    return target_path
