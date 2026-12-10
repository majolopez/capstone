"""Download MRBench V1 dataset and official human annotation rubric PDF."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import requests

from majo.config import ExperimentConfig, load_config

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    url: str,
    dest: str | Path,
    force: bool = False,
    timeout: int = 60,
) -> Path:
    """Download a remote file to `dest` via streaming HTTP GET."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and not force:
        logger.info("Skipping existing file: %s (sha256=%s)", dest_path, _sha256_file(dest_path)[:12])
        return dest_path

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    logger.info("Downloading %s -> %s", url, dest_path)
    response = requests.get(url, stream=True, timeout=timeout)
    response.raise_for_status()

    with tmp_path.open("wb") as fh:
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                fh.write(chunk)

    tmp_path.replace(dest_path)
    logger.info(
        "Saved %s (%d bytes, sha256=%s)",
        dest_path,
        dest_path.stat().st_size,
        _sha256_file(dest_path)[:12],
    )
    return dest_path


def download_dataset(
    config: ExperimentConfig,
    force: bool = False,
    include_rubric: bool = True,
) -> dict[str, Path]:
    """Download MRBench_V1.json and optionally the official rubric PDF."""
    config.paths.data_raw.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    outputs["mrbench_json"] = download_file(
        url=config.dataset.mrbench_url,
        dest=config.raw_dataset_path,
        force=force,
    )

    if include_rubric:
        outputs["rubric_pdf"] = download_file(
            url=config.dataset.rubric_pdf_url,
            dest=config.rubric_pdf_path,
            force=force,
        )

    return outputs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download MRBench_V1.json and the official pedagogical rubric PDF."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    parser.add_argument(
        "--skip-rubric",
        action="store_true",
        help="Skip downloading the official human evaluation guideline PDF.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    config = load_config(args.config)
    outputs = download_dataset(config, force=args.force, include_rubric=not args.skip_rubric)
    for key, path in outputs.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
