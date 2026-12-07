"""Loading and cleaning of the processed Warwick LG M50 dataset (see scripts/prepare_m50.py).

Data-quality issues handled here (all observed in the raw files):
  * the cycler clock restarts at every test file -> contiguous *segments* are rebuilt from
    backwards jumps and gaps;
  * a disconnected thermocouple logs -3276.8 °C for a whole file on one cell -> masked;
  * 10 mV voltage / 0.1 °C temperature quantisation in the cycling files -> the electrical
    model is identified on the RPT files (0.1 mV resolution), the thermal one on cycling.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path(__file__).resolve().parents[3] / "data" / "processed"
INSTRUMENTED = ("VP010", "VP011", "VP012")
VALID_T = (-20.0, 80.0)


def _segments(t: np.ndarray, max_gap_s: float) -> np.ndarray:
    dt = np.diff(t, prepend=t[0])
    return np.cumsum((dt <= 0) | (dt > max_gap_s))


def load_cycling(cell: str, path: Path | None = None, max_gap_s: float = 5.0) -> pd.DataFrame:
    path = path or PROCESSED / "m50_cycling.parquet"
    df = pd.read_parquet(
        path,
        columns=["cell", "t_s", "status", "voltage_v", "current_a", "t_surf_c", "t_core_c"],
        filters=[("cell", "==", cell)],
    )
    df = df.drop(columns="cell").reset_index(drop=True)
    for col in ("t_surf_c", "t_core_c"):
        df.loc[~df[col].between(*VALID_T), col] = np.nan
    df["segment"] = _segments(df["t_s"].to_numpy(), max_gap_s)
    return df


def load_rpt(cell: str, path: Path | None = None) -> pd.DataFrame:
    path = path or PROCESSED / "m50_rpt.parquet"
    df = pd.read_parquet(path, filters=[("cell", "==", cell)]).drop(columns="cell")
    return df.reset_index(drop=True)


@dataclass
class Series:
    """A contiguous, uniformly resampled record ready for model fitting."""

    t: np.ndarray  # [s]
    i: np.ndarray  # [A], positive = charge
    v: np.ndarray  # [V]
    t_surf: np.ndarray  # [°C]
    t_core: np.ndarray  # [°C] (NaN if not measured)
    dt: float

    def __len__(self) -> int:
        return self.t.size

    def slice(self, a: int, b: int) -> Series:
        return Series(
            self.t[a:b], self.i[a:b], self.v[a:b], self.t_surf[a:b], self.t_core[a:b], self.dt
        )


def resample_segments(df: pd.DataFrame, dt: float, min_len_s: float = 3600.0) -> list[Series]:
    """Average each contiguous segment on a uniform `dt` grid (ZOH-consistent block means)."""
    out = []
    for _, seg in df.groupby("segment", sort=True):
        t = seg["t_s"].to_numpy()
        if t[-1] - t[0] < min_len_s:
            continue
        bins = np.floor((t - t[0]) / dt).astype(int)
        g = seg.assign(_b=bins).groupby("_b")
        agg = g[["current_a", "voltage_v", "t_surf_c", "t_core_c"]].mean()
        full = agg.reindex(np.arange(bins.max() + 1)).interpolate(limit=3)
        if full[["current_a", "voltage_v", "t_surf_c"]].isna().any().any():
            continue  # do not invent data across holes
        out.append(
            Series(
                t=t[0] + full.index.to_numpy() * dt,
                i=full["current_a"].to_numpy(),
                v=full["voltage_v"].to_numpy(),
                t_surf=full["t_surf_c"].to_numpy(),
                t_core=full["t_core_c"].to_numpy(),
                dt=dt,
            )
        )
    return out
