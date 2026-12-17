"""Download the ULB credit-card fraud dataset (a public dataset hosted on Kaggle).

It is a plain public dataset, not a competition: the Kaggle CLI downloads it without an
account, API key, or rules agreement.

Usage:
    python -m fraud.data.download
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from fraud.config import load_config

REQUIRED_FILE = "creditcard.csv"


def download_dataset(dataset: str, raw_dir: Path) -> None:
    """Download and unzip the dataset CSV into ``raw_dir`` (idempotent)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if (raw_dir / REQUIRED_FILE).exists():
        print(f"{REQUIRED_FILE} already present in {raw_dir}; skipping download.")
        return

    # Prefer the CLI installed next to the running interpreter (works without activating the venv).
    venv_cli = Path(sys.executable).parent / "kaggle"
    kaggle_cli = str(venv_cli) if venv_cli.exists() else shutil.which("kaggle")
    if kaggle_cli is None:
        sys.exit("Kaggle CLI not found. Install dependencies with `make setup`.")

    result = subprocess.run(
        [kaggle_cli, "datasets", "download", dataset, "-p", str(raw_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        sys.exit(f"Kaggle download failed:\n{result.stderr or result.stdout}")

    for archive in raw_dir.glob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(raw_dir)
        archive.unlink()

    if not (raw_dir / REQUIRED_FILE).exists():
        sys.exit(f"Download finished but {REQUIRED_FILE} is missing.")
    print(f"Downloaded {REQUIRED_FILE} to {raw_dir}")


def main() -> None:
    """CLI entry point."""
    cfg = load_config()
    download_dataset(cfg.data.kaggle_dataset, cfg.paths.raw_dir)


if __name__ == "__main__":
    main()
