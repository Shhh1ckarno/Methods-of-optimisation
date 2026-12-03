import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Data:
    units: tuple[str, ...]
    hours: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    variable: np.ndarray
    online_cost: np.ndarray
    start_cost: np.ndarray
    initial: np.ndarray
    demand: np.ndarray
    reserve: np.ndarray
    available: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.hours), len(self.units)


def from_frames(fleet: pd.DataFrame, profile: pd.DataFrame) -> Data:
    return Data(
        tuple(fleet.unit),
        profile.hour.to_numpy(int),
        fleet.min_mw.to_numpy(float),
        fleet.max_mw.to_numpy(float),
        fleet.variable_per_mwh.to_numpy(float),
        fleet.online_per_hour.to_numpy(float),
        fleet.start_cost.to_numpy(float),
        fleet.initial_on.to_numpy(float),
        profile.demand_mw.to_numpy(float),
        profile.reserve_mw.to_numpy(float),
        np.ones((len(profile), len(fleet))),
    )


def load(directory: Path) -> tuple[Data, dict]:
    fleet = pd.read_csv(directory / "generators.csv")
    profile = pd.read_csv(directory / "demand.csv")
    params = json.loads((directory / "params.json").read_text(encoding="utf-8"))
    return from_frames(fleet, profile), params
