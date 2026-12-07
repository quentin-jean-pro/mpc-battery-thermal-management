"""Download and convert the Warwick LG M50 core-temperature dataset to tidy parquet.

Dataset: Gulsoy, Vincent, Ngo, Faraji Niri, Marco (2026). "Dataset of internal temperature
during lithium-ion battery ageing", Mendeley Data, V2, doi:10.17632/bf6fksxpp2.2 (CC BY 4.0).

The archive is a single 2.3 GB solid 7z (28 GB uncompressed). Only the files this project
needs are extracted (short-term ageing cycles + reference performance tests, ~0.3 GB).

Usage:
    uv run --extra data python scripts/prepare_m50.py            # download + extract + convert
    uv run --extra data python scripts/prepare_m50.py --archive path/to/archive.7z

Outputs (data/processed/):
    m50_cycling.parquet  1 Hz cycling (C/3 CC-CV charge, 1C discharge), surface + core temperature
    m50_rpt.parquet      reference performance tests (capacity, pulses), high-resolution voltage,
                         temperatures re-aligned from their own 10 Hz logger
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

MIN_ALIGN_CORR = 0.5
ZIP_API = "https://data.mendeley.com/public-api/zip/bf6fksxpp2/download/2"
ARCHIVE_NAME = "CoreTemperature_AgeingStudy.7z"
ARCHIVE_SHA256 = "973ccb4fc2ba171f57d71090c8b9de942fba9274cb88abb8115786e4601c0844"
MEMBERS = {
    "cycling": "CoreTemperature_AgeingStudy/ShortTermAgeing_100cycles/100cycles_dataTable.mat",
    "rpt": "CoreTemperature_AgeingStudy/ShortTermAgeing_100cycles/ShortTerm_RPT_dataTable.mat",
}


# --------------------------------------------------------------------------- download
def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download_archive() -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW / ARCHIVE_NAME
    if archive.exists() and sha256(archive) == ARCHIVE_SHA256:
        return archive
    zpath = RAW / "bf6fksxpp2-2.zip"
    if not zpath.exists():
        print(f"Downloading dataset zip (~2.3 GB) to {zpath} ...")
        with urllib.request.urlopen(ZIP_API, timeout=120) as r, zpath.open("wb") as f:
            shutil.copyfileobj(r, f, length=1 << 24)
    with zipfile.ZipFile(zpath) as z:
        member = next(n for n in z.namelist() if n.endswith(ARCHIVE_NAME))
        with z.open(member) as src, archive.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 24)
    if sha256(archive) != ARCHIVE_SHA256:
        sys.exit("SHA-256 mismatch on the extracted archive: aborting.")
    zpath.unlink()
    return archive


def extract(archive: Path) -> dict[str, Path]:
    targets = {k: RAW / m for k, m in MEMBERS.items()}
    missing = [m for k, m in MEMBERS.items() if not targets[k].exists()]
    if missing:
        sevenzip = shutil.which("7z") or shutil.which("7za")
        default_win = Path("C:/Program Files/7-Zip/7z.exe")
        if sevenzip is None and default_win.exists():
            sevenzip = str(default_win)
        if sevenzip is None:
            sys.exit(
                "7-Zip is required to extract the solid LZMA2 archive (apt install p7zip-full)."
            )
        subprocess.run([sevenzip, "x", "-y", f"-o{RAW}", str(archive), *missing], check=True)
    return targets


# --------------------------------------------------------------------------- MATLAB tables
def _blocks(x) -> list[np.ndarray]:
    """Descend MATLAB cell nesting until reaching per-test numeric/string column blocks.

    The tables store one row per cell; each variable is a cell array of test blocks, each
    block being an (n, 1) array -- or, for categorical labels, an (n, 1) cell of 1x1 strings.
    """
    if not isinstance(x, np.ndarray):
        return [np.atleast_1d(np.asarray(x))]
    if x.dtype != object:
        return [x.ravel()]
    flat = x.ravel()
    if flat.size == 0:
        return []
    first = flat[0]
    if (
        isinstance(first, np.ndarray)
        and first.dtype != object
        and first.size == 1
        and flat.size > 1
    ):
        # column of scalar cells (e.g. status strings): this level *is* the block
        return [np.array([np.asarray(e).ravel()[0] if np.size(e) else "" for e in flat])]
    out: list[np.ndarray] = []
    for e in flat:
        out.extend(_blocks(e))
    return out


def _seconds(arr: np.ndarray, numeric_scale: float) -> np.ndarray:
    """MATLAB `duration` columns arrive as timedelta64; numeric columns use `numeric_scale`."""
    arr = np.asarray(arr)
    if np.issubdtype(arr.dtype, np.timedelta64):
        return arr / np.timedelta64(1, "s")
    return arr.astype(float) * numeric_scale


def load_table(path: Path) -> pd.DataFrame:
    import re

    import matio  # optional dependency: `--extra data`

    tables = [v for v in matio.load_from_mat(str(path)).values() if isinstance(v, pd.DataFrame)]
    df = tables[0]
    df.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in df.columns]
    return df


def tidy_cycling(df: pd.DataFrame) -> pd.DataFrame:
    cols = {
        "Step": "step",
        "Status": "status",
        "Prog Time": "t_ms",
        "Cycle No": "cycle",
        "Voltage [V]": "voltage_v",
        "Current [A]": "current_a",
        "Capacity [Ah]": "capacity_ah",
        "Surf Temp [C]": "t_surf_c",
        "Core Temp [C]": "t_core_c",
    }
    frames = []
    for _, row in df.iterrows():
        blocks = {new: _blocks(row[old]) for old, new in cols.items()}
        n = sum(b.size for b in blocks["t_ms"])
        data = {}
        for k, bl in blocks.items():
            arr = np.concatenate(bl) if bl else np.array([])
            data[k] = arr if arr.size == n else np.full(n, np.nan)
        data["t_s"] = _seconds(data.pop("t_ms"), numeric_scale=1e-3)  # cycler logs ms
        f = pd.DataFrame(data)
        f.insert(0, "cell", str(row["Cell Name"]))
        f.insert(1, "instrumented", str(row["Condition"]).lower().startswith("instr"))
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    for k in ("voltage_v", "current_a", "capacity_ah", "t_surf_c", "t_core_c", "step", "cycle"):
        out[k] = pd.to_numeric(out[k], errors="coerce")
    out["status"] = out["status"].astype(str).astype("category")
    out["cell"] = out["cell"].astype("category")
    return out


def _align_lag(t_e, i, t_temp, temp, max_lag_s: float = 7200.0) -> tuple[float, float]:
    """Clock offset between the cycler and the temperature logger.

    Joule heating makes dT/dt follow I^2 with a short thermal delay, so the lag that maximises
    the cross-correlation of I^2 and dT/dt (both on a 1 s grid) recovers the offset.
    """
    from scipy.signal import correlate

    ge = np.arange(t_e.min(), t_e.max(), 1.0)
    gt = np.arange(t_temp.min(), t_temp.max(), 1.0)
    if ge.size < 1000 or gt.size < 1000:
        return 0.0, float("nan")
    a = np.interp(ge, t_e, np.nan_to_num(i) ** 2)
    temp_s = pd.Series(temp).interpolate().bfill().ffill()
    temp_s = temp_s.rolling(51, center=True, min_periods=1).mean().to_numpy()
    b = np.gradient(np.interp(gt, t_temp, temp_s))
    if a.std() == 0 or b.std() == 0:
        return 0.0, float("nan")
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    c = correlate(a, b, mode="full", method="fft")  # one FFT instead of a lag sweep
    shift = np.arange(c.size) - (b.size - 1)  # a[n + shift] <-> b[n]
    overlap = np.minimum(a.size, shift + b.size) - np.maximum(0, shift)
    lag = ge[0] + shift - gt[0]  # cycler time = logger time + lag
    ok = (np.abs(lag) <= max_lag_s) & (overlap > 1000)
    if not ok.any():
        return 0.0, float("nan")
    score = np.where(ok, c / np.maximum(overlap, 1), -np.inf)
    best = int(np.argmax(score))
    return float(lag[best]), float(score[best])


def tidy_rpt(df: pd.DataFrame) -> pd.DataFrame:
    elec = {
        "Step": "step",
        "Status": "status",
        "Prog Time": "t_s",
        "Voltage [V]": "voltage_v",
        "Current": "current_a",
        "Capacity [Ah]": "capacity_ah",
    }
    frames, alignment = [], []
    for _, row in df.iterrows():
        e_blocks = {new: _blocks(row[old]) for old, new in elec.items()}
        tt_blocks = _blocks(row["Time Temp"])
        ts_blocks = _blocks(row["Surf Temp [C]"])
        tc_blocks = _blocks(row["Core Temp [C]"])
        for b in range(len(e_blocks["t_s"])):
            cols = {k: v[b] for k, v in e_blocks.items()}
            cols["t_s"] = _seconds(cols["t_s"], numeric_scale=1.0)
            f = pd.DataFrame(
                {k: pd.to_numeric(np.asarray(v), errors="coerce") for k, v in cols.items()}
            )
            f["t_surf_c"] = np.nan
            f["t_core_c"] = np.nan
            if b < len(tt_blocks) and tt_blocks[b].size:
                t_temp = _seconds(tt_blocks[b], numeric_scale=1e-3)  # temperature logger: ms
                ts = np.asarray(ts_blocks[b], dtype=float)
                tc = (
                    np.asarray(tc_blocks[b], dtype=float)
                    if b < len(tc_blocks)
                    else np.full_like(ts, np.nan)
                )
                n = min(t_temp.size, ts.size, tc.size)  # some logger blocks are ragged
                t_temp, ts, tc = t_temp[:n], ts[:n], tc[:n]
                ref = tc if np.isfinite(tc).any() else ts
                lag, score = (
                    _align_lag(f.t_s.to_numpy(), f.current_a.to_numpy(), t_temp, ref)
                    if n >= 100 and len(f) >= 100
                    else (0.0, float("nan"))
                )
                # Only trust the re-aligned temperatures when the I^2 / dT/dt correlation is clear;
                # otherwise leave them missing rather than silently mis-aligned.
                trusted = bool(np.isfinite(score) and score >= MIN_ALIGN_CORR)
                alignment.append(
                    {
                        "cell": str(row["Cell Name"]),
                        "rpt": b,
                        "lag_s": lag,
                        "corr": score,
                        "trusted": trusted,
                    }
                )
                if trusted:
                    f["t_surf_c"] = np.interp(f.t_s, t_temp + lag, ts)
                    if np.isfinite(tc).any():
                        f["t_core_c"] = np.interp(f.t_s, t_temp + lag, tc)
                print(
                    f"  {row['Cell Name']} RPT {b}: clock offset {lag:+.0f} s "
                    f"(corr {score:.2f}, {'kept' if trusted else 'dropped'})"
                )
            f.insert(0, "cell", str(row["Cell Name"]))
            f.insert(1, "instrumented", str(row["Condition"]).lower().startswith("instr"))
            f.insert(2, "rpt", b)
            frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out["cell"] = out["cell"].astype("category")
    out.attrs["alignment"] = alignment
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--archive", type=Path, help="already-downloaded CoreTemperature_AgeingStudy.7z")
    args = p.parse_args()
    archive = args.archive or download_archive()
    paths = extract(archive)
    OUT.mkdir(parents=True, exist_ok=True)

    print("Converting cycling table (≈1 min) ...")
    cyc = tidy_cycling(load_table(paths["cycling"]))
    cyc.to_parquet(OUT / "m50_cycling.parquet", index=False)
    print(f"  m50_cycling.parquet: {len(cyc):,} rows")

    print("Converting RPT table (≈4 min) ...")
    rpt = tidy_rpt(load_table(paths["rpt"]))
    import json

    (OUT / "m50_rpt_alignment.json").write_text(json.dumps(rpt.attrs.pop("alignment"), indent=1))
    rpt.to_parquet(OUT / "m50_rpt.parquet", index=False)
    print(f"  m50_rpt.parquet: {len(rpt):,} rows")


if __name__ == "__main__":
    main()
