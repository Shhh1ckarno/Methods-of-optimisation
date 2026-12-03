import numpy as np
import pandas as pd

from .data_io import Data

TOLERANCE = 1e-6


def check(
    data: Data, plan: pd.DataFrame, expected: float, multiplier: float = 1.0,
    integer: bool = True,
) -> tuple[pd.DataFrame, float]:
    order = pd.MultiIndex.from_product([data.hours, data.units], names=["hour", "unit"])
    ordered = plan.set_index(["hour", "unit"]).reindex(order)
    if len(plan) != len(order) or ordered[["power_mw", "online", "start"]].isna().any().any():
        raise ValueError("Таблица плана должна содержать одну строку для каждой пары час-генератор.")
    power, online, start = (
        ordered[column].to_numpy().reshape(data.shape)
        for column in ("power_mw", "online", "start")
    )
    previous = np.vstack([data.initial, online[:-1]])
    objective = float(np.sum(power * data.variable + online * data.online_cost + start * data.start_cost))
    checks = [
        ("power_nonnegative", -power),
        ("power_physical_maximum", power - data.maximum),
        ("online_nonnegative", -online),
        ("availability_and_online_upper", online - data.available),
        ("start_nonnegative", -start),
        ("start_upper_bound", start - 1),
        ("demand_balance", np.abs(power.sum(axis=1) - data.demand)),
        ("spinning_reserve", data.demand + data.reserve - online @ data.maximum),
        ("minimum_output", data.minimum * online - power),
        ("big_m", power - multiplier * data.maximum * online),
        ("start_lower", online - previous - start),
        ("start_requires_online", start - online),
        ("start_requires_off_before", start + previous - 1),
        ("objective_value", np.array([abs(objective - expected)])),
    ]
    if integer:
        checks += [("online_binary", np.abs(online - np.rint(online))),
                   ("start_binary", np.abs(start - np.rint(start)))]
    rows = []
    for name, violations in checks:
        bad = ~np.isfinite(violations) | (violations > TOLERANCE)
        rows.append({
            "check": name,
            "max_violation": float(np.maximum(violations, 0).max()),
            "violations": int(bad.sum()),
            "passed": not bool(bad.any()),
        })
    return pd.DataFrame(rows), objective
