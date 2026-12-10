"""Load the raw OULAD tables with memory-friendly dtypes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from earlyalert.data.download import REQUIRED_FILES, is_complete

# studentVle has ~10M rows: read only what we need, as compact integers.
_VLE_DTYPES = {"id_student": "int32", "id_site": "int32", "date": "int16", "sum_click": "int32"}


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    if not is_complete(raw_dir):
        missing = [f for f in REQUIRED_FILES if not (raw_dir / f).exists()]
        raise FileNotFoundError(f"Missing raw files in {raw_dir}: {missing}")

    tables = {}
    for fname in REQUIRED_FILES:
        name = fname.removesuffix(".csv")
        if name == "studentVle":
            df = pd.read_csv(
                raw_dir / fname,
                usecols=["code_module", "code_presentation", *_VLE_DTYPES],
                dtype={**_VLE_DTYPES, "code_module": "category", "code_presentation": "category"},
            )
        else:
            # OULAD uses "?" for missing values (imd_band, dates, scores)
            df = pd.read_csv(raw_dir / fname, na_values=["?"])
        tables[name] = df
    return tables
