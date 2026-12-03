import json
from pathlib import Path

import numpy as np
import pandas as pd

N, Q, Y = 1, 1, 26
SEED = 10000 + 100 * Q + N
VARIANT = 1 + (17 * N + 7 * Q + Y) % 20
BASE_DEMAND = np.array([130, 155, 175, 126, 230, 256, 245, 220, 198, 185, 171, 138])
TYPES = [
    ("Угольный", 60, 150, 21, 750, 1100, 1),
    ("Парогазовый", 30, 105, 30, 135, 750, 0),
    ("Газовый", 20, 90, 46, 100, 420, 0),
    ("Пиковый", 10, 65, 75, 50, 180, 0),
]
UNIT_COLUMNS = [
    "unit", "type", "min_mw", "max_mw", "variable_per_mwh",
    "online_per_hour", "start_cost", "initial_on",
]


def instance(size: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    demand = BASE_DEMAND + rng.integers(-5, 6, len(BASE_DEMAND))
    fleet = []
    for i in range(size):
        kind, minimum, maximum, variable, online, start, initial = TYPES[i % len(TYPES)]
        if i >= len(TYPES):
            maximum = int(round(maximum * rng.uniform(0.90, 1.10)))
            variable = int(round(variable * rng.uniform(0.90, 1.10)))
            start = int(round(start * rng.uniform(0.85, 1.15)))
        fleet.append((f"G{i + 1}", kind, minimum, maximum, variable, online, start, initial))

    demand = np.rint(demand * size / len(TYPES)).astype(int)
    profile = pd.DataFrame({
        "hour": np.arange(1, len(demand) + 1),
        "demand_mw": demand,
        "reserve_mw": np.ceil(0.12 * demand).astype(int),
    })
    return pd.DataFrame(fleet, columns=UNIT_COLUMNS), profile


def generate(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fleet, profile = instance(4, SEED)
    fleet.to_csv(directory / "generators.csv", index=False)
    profile.to_csv(directory / "demand.csv", index=False)
    params = {
        "N": N, "Q": Q, "Y": Y, "variant": VARIANT, "seed": SEED,
        "hour_length": 1,
        "outage": {"unit": "G2", "from_hour": 5, "to_hour": 9},
        "stress_demand_factor": 1.24,
        "reserve_share": 0.12,
        "loose_m_multiplier": 1000,
        "scale_sizes": [4, 10, 20, 40],
        "scale_repeats": 3,
        "scale_time_limit_s": 3.0,
    }
    (directory / "params.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
