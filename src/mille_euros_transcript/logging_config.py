from __future__ import annotations

import logging
import time
from pathlib import Path


def configure_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    current_date = time.strftime("%Y-%m-%d")

    logging.basicConfig(
        filename=log_dir / f"{current_date}.log",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )
