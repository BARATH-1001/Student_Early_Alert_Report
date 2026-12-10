"""Stage 1 - Data ingestion: download and unpack the OULAD dataset."""

from __future__ import annotations

import io
import shutil
import zipfile
from pathlib import Path

import requests

REQUIRED_FILES = [
    "courses.csv",
    "assessments.csv",
    "vle.csv",
    "studentInfo.csv",
    "studentRegistration.csv",
    "studentAssessment.csv",
    "studentVle.csv",
]


def is_complete(raw_dir: Path) -> bool:
    return all((raw_dir / f).exists() for f in REQUIRED_FILES)


def _extract_csvs(zip_bytes: bytes, raw_dir: Path) -> None:
    """Extract every required CSV, also looking inside nested zip files."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            base = Path(name).name
            if base in REQUIRED_FILES:
                with zf.open(name) as src, open(raw_dir / base, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            elif base.lower().endswith(".zip"):
                _extract_csvs(zf.read(name), raw_dir)


def download_oulad(raw_dir: Path, urls: list[str], force: bool = False) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    if is_complete(raw_dir) and not force:
        print(f"OULAD already present in {raw_dir}")
        return raw_dir

    errors = []
    for url in urls:
        try:
            print(f"Downloading OULAD from {url} ...")
            resp = requests.get(url, timeout=300)
            resp.raise_for_status()
            _extract_csvs(resp.content, raw_dir)
            if is_complete(raw_dir):
                print(f"Saved {len(REQUIRED_FILES)} CSV files to {raw_dir}")
                return raw_dir
            errors.append(f"{url}: archive did not contain all required files")
        except (requests.RequestException, zipfile.BadZipFile) as exc:
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        "Could not download OULAD. Download it manually from "
        "https://analyse.kmi.open.ac.uk/open_dataset and unzip the CSVs into "
        f"{raw_dir}.\n" + "\n".join(errors)
    )
