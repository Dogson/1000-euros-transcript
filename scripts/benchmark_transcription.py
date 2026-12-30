from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

from mille_euros_transcript.audio import get_audio_file_suffix
from mille_euros_transcript.batch import load_episode_manifest
from mille_euros_transcript.local_asr import (
    SAMPLE_RATE,
    TranscribeCppEngine,
    decode_audio_to_pcm,
)
from mille_euros_transcript.models import get_model_spec
from mille_euros_transcript.transcript_quality import find_transcript_issues

DEFAULT_RSS_URL = "https://radiofrance-podcast.net/podcast09/rss_10206.xml"
DEFAULT_MODELS = [
    "cohere-transcribe-2.0-nano",
    "cohere-transcribe-2.0",
    "parakeet-ultra",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark local transcription models on real episodes."
    )
    parser.add_argument("--rss-url", default=DEFAULT_RSS_URL)
    parser.add_argument(
        "--indices",
        default="0,3,8",
        help="Comma-separated RSS entry indices when --manifest is not used.",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Model names from mille_euros_transcript.models.MODEL_SPECS.",
    )
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--backend", default="vulkan")
    parser.add_argument("--language", default="fr")
    parser.add_argument("--style", default="clean")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "mille-euros-benchmark-cache",
    )

    return parser


def _select_episodes(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.manifest is not None:
        episodes = load_episode_manifest(args.manifest)
        if args.limit is not None:
            episodes = episodes[: args.limit]

        return [
            {
                "id": episode.id,
                "title": episode.title,
                "audio_url": episode.audio_url,
            }
            for episode in episodes
        ]

    with urllib.request.urlopen(args.rss_url, timeout=60) as response:
        feed_xml = response.read()

    root = ET.fromstring(feed_xml)
    items = root.findall("./channel/item")
    indices = [int(value) for value in args.indices.split(",") if value.strip()]
    episodes: list[dict[str, Any]] = []

    for index in indices:
        if index < 0 or index >= len(items):
            raise ValueError(f"RSS entry index {index} is out of range.")
        item = items[index]
        enclosure = item.find("enclosure")
        audio_url = enclosure.get("url") if enclosure is not None else None
        if not audio_url:
            raise ValueError(f"RSS entry {index} does not contain an audio enclosure.")

        title_element = item.find("title")
        episodes.append(
            {
                "id": f"rss-{index}",
                "title": (title_element.text or "").strip() if title_element is not None else "",
                "audio_url": audio_url,
            }
        )

    return episodes


def _ensure_audio(episode: dict[str, Any], cache_dir: Path) -> Path:
    suffix = get_audio_file_suffix(episode["audio_url"])
    target = cache_dir / f"{episode['id']}{suffix}"

    if target.is_file() and target.stat().st_size > 100_000:
        return target

    logging.info("Downloading %s (%s).", episode["title"], episode["audio_url"])
    temporary = target.with_suffix(target.suffix + ".part")

    with requests.get(episode["audio_url"], stream=True, timeout=120) as response:
        response.raise_for_status()
        with temporary.open("wb") as audio_file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    audio_file.write(chunk)

    temporary.replace(target)

    return target


def _model_options(model_name: str, args: argparse.Namespace) -> dict[str, Any]:
    options: dict[str, Any] = {"language": args.language}

    if model_name.startswith("cohere"):
        options["transcript_style"] = args.style

    return options


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    episodes = _select_episodes(args)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir = args.output or Path(tempfile.gettempdir()) / "mille-euros-benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)

    pcm_by_episode: dict[str, Any] = {}

    for episode in episodes:
        audio_path = _ensure_audio(episode, args.cache_dir)
        pcm = decode_audio_to_pcm(audio_path)
        pcm_by_episode[episode["id"]] = pcm
        print(
            f"{episode['id']}: {len(pcm) / SAMPLE_RATE:.1f}s audio - {episode['title']}",
            flush=True,
        )

    results: dict[str, Any] = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "backend": args.backend,
        "episodes": episodes,
        "models": {},
    }
    first_pcm = pcm_by_episode[episodes[0]["id"]]

    for model_name in args.models:
        spec = get_model_spec(model_name)
        model_path = args.models_dir / spec.filename
        options = _model_options(model_name, args)
        engine = TranscribeCppEngine(backend=args.backend)

        try:
            warmup_begin = time.perf_counter()
            engine.transcribe_pcm(
                first_pcm[: 30 * SAMPLE_RATE],
                model_path,
                **options,
            )
            warmup_seconds = time.perf_counter() - warmup_begin
            rows: list[dict[str, Any]] = []
            print(f"\n=== {model_name} (load+warmup {warmup_seconds:.2f}s)", flush=True)

            for episode in episodes:
                pcm = pcm_by_episode[episode["id"]]
                audio_seconds = len(pcm) / SAMPLE_RATE
                started = time.perf_counter()
                transcript = engine.transcribe_pcm(pcm, model_path, **options)
                elapsed = time.perf_counter() - started
                issues = list(
                    dict.fromkeys(
                        [*find_transcript_issues(transcript.text), *transcript.issues]
                    )
                )
                text_path = output_dir / f"{model_name}__{episode['id']}.txt"
                text_path.write_text(transcript.text, encoding="utf-8")
                rows.append(
                    {
                        "episode_id": episode["id"],
                        "title": episode["title"],
                        "audio_seconds": audio_seconds,
                        "elapsed_seconds": elapsed,
                        "realtime_factor": audio_seconds / elapsed,
                        "characters": len(transcript.text),
                        "issues": issues,
                        "backend": transcript.backend,
                        "text_path": str(text_path),
                    }
                )
                print(
                    f"  {episode['id']}: {audio_seconds:.1f}s audio in {elapsed:.1f}s "
                    f"({audio_seconds / elapsed:.0f}x) chars={len(transcript.text)} "
                    f"issues={issues or 'none'}",
                    flush=True,
                )

            results["models"][model_name] = {
                "model_file": str(model_path),
                "load_and_warmup_seconds": warmup_seconds,
                "rows": rows,
            }
        finally:
            engine.close()

    (output_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nResults written to {output_dir / 'results.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
