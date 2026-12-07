"""Open-circuit voltage as a monotone, differentiable piecewise-linear table."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class OCVTable:
    def __init__(self, soc: np.ndarray, ocv: np.ndarray):
        soc = np.asarray(soc, dtype=float)
        ocv = np.asarray(ocv, dtype=float)
        order = np.argsort(soc)
        soc, ocv = soc[order], ocv[order]
        if np.any(np.diff(soc) <= 0):
            raise ValueError("SOC breakpoints must be strictly increasing")
        # enforce monotonicity (OCV of an intercalation cell is non-decreasing in SOC)
        ocv = np.maximum.accumulate(ocv)
        # The extreme points are the least reliable (incomplete relaxation, noise at cut-off):
        # a flat end segment would make SOC unobservable there for an estimator, and the end
        # slope is reused for extrapolation. Replace it by extrapolating its neighbour.
        if len(soc) >= 3:
            if ocv[1] <= ocv[0]:
                ocv[0] = ocv[1] - (ocv[2] - ocv[1]) / (soc[2] - soc[1]) * (soc[1] - soc[0])
            if ocv[-1] <= ocv[-2]:
                ocv[-1] = ocv[-2] + (ocv[-2] - ocv[-3]) / (soc[-2] - soc[-3]) * (soc[-1] - soc[-2])
        self.soc_np, self.ocv_np = soc, ocv
        self.soc = torch.as_tensor(soc, dtype=torch.float64)
        self.ocv = torch.as_tensor(ocv, dtype=torch.float64)
        self.slope = (self.ocv[1:] - self.ocv[:-1]) / (self.soc[1:] - self.soc[:-1])

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        """Linear interpolation, linear extrapolation with the end slopes."""
        z = torch.as_tensor(z, dtype=torch.float64)
        idx = torch.clamp(
            torch.searchsorted(self.soc, z.detach().contiguous()) - 1, 0, len(self.soc) - 2
        )
        return self.ocv[idx] + self.slope[idx] * (z - self.soc[idx])

    def inverse(self, v: np.ndarray | float) -> np.ndarray:
        """SOC from a relaxed voltage (used to initialise the estimator)."""
        return np.interp(v, self.ocv_np, self.soc_np)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"soc": self.soc_np.tolist(), "ocv": self.ocv_np.tolist()}))

    @classmethod
    def from_json(cls, path: Path) -> OCVTable:
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["soc"]), np.array(d["ocv"]))
