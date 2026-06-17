from __future__ import annotations

import argparse
from pathlib import Path

import requests

from src.config import DATA_SOURCES, RAW_DIR


def download_file(url: str, destination: Path, timeout: int = 60) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    destination.write_bytes(response.content)


def write_sources_file(raw_dir: Path = RAW_DIR) -> None:
    lines = [
        "# Data Sources",
        "",
        "All raw datasets are downloaded automatically by `scripts/run_pipeline.py`.",
        "",
    ]
    for name, meta in DATA_SOURCES.items():
        lines.extend(
            [
                f"## {name}",
                f"- URL: {meta['url']}",
                f"- Local file: `data/raw/{meta['file']}`",
                f"- Description: {meta['description']}",
                "",
            ]
        )
    (raw_dir / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


def download_all(raw_dir: Path = RAW_DIR, force: bool = False) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for source in DATA_SOURCES.values():
        destination = raw_dir / source["file"]
        if destination.exists() and not force:
            downloaded.append(destination)
            continue
        download_file(source["url"], destination)
        downloaded.append(destination)
    write_sources_file(raw_dir)
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public football datasets.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing raw files.")
    args = parser.parse_args()
    for path in download_all(force=args.force):
        print(path)


if __name__ == "__main__":
    main()
