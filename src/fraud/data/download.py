"""Download the IEEE-CIS competition files from Kaggle.

Authentication is handled entirely by the Kaggle CLI (run ``.venv/bin/kaggle auth login``
once, or provide a token via ``~/.kaggle/``); this module never reads or handles keys.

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

# Only the labeled files are needed; Kaggle's test files have no labels.
REQUIRED_FILES = ("train_transaction.csv", "train_identity.csv")


def download_competition(competition: str, raw_dir: Path) -> None:
    """Download and unzip the required competition CSVs into ``raw_dir`` (idempotent)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if all((raw_dir / name).exists() for name in REQUIRED_FILES):
        print(f"Data already present in {raw_dir}; skipping download.")
        return

    # Prefer the CLI installed next to the running interpreter (works without activating the venv).
    venv_cli = Path(sys.executable).parent / "kaggle"
    kaggle_cli = str(venv_cli) if venv_cli.exists() else shutil.which("kaggle")
    if kaggle_cli is None:
        sys.exit("Kaggle CLI not found. Install dependencies with `make setup`.")

    for name in REQUIRED_FILES:
        result = subprocess.run(
            [
                kaggle_cli,
                "competitions",
                "download",
                "-c",
                competition,
                "-f",
                name,
                "-p",
                str(raw_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            sys.exit(
                f"Kaggle download failed:\n{result.stderr or result.stdout}\n"
                "Log in once with `.venv/bin/kaggle auth login`, and accept the competition "
                f"rules at https://www.kaggle.com/competitions/{competition}/rules"
            )

    for archive in raw_dir.glob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(raw_dir)
        archive.unlink()

    missing = [n for n in REQUIRED_FILES if not (raw_dir / n).exists()]
    if missing:
        sys.exit(f"Download finished but files are missing: {missing}")
    print(f"Downloaded {', '.join(REQUIRED_FILES)} to {raw_dir}")


def main() -> None:
    """CLI entry point."""
    cfg = load_config()
    download_competition(cfg.data.kaggle_competition, cfg.paths.raw_dir)


if __name__ == "__main__":
    main()
