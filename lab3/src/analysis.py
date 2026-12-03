from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from .data_io import Data, from_frames
from .generate_data import instance
from .model import build
from .solver import solve


def scenarios(data: Data, params: dict) -> dict[str, Data]:
    outage = params["outage"]
    available = data.available.copy()
    affected = (data.hours >= outage["from_hour"]) & (data.hours <= outage["to_hour"])
    available[affected, data.units.index(outage["unit"])] = 0.0
    demand = np.ceil(data.demand * params["stress_demand_factor"])
    return {
        "base": data,
        "shortage": replace(data, available=available),
        "stress": replace(data, demand=demand, reserve=np.ceil(params["reserve_share"] * demand)),
    }


def plan_frame(data: Data, schedule: tuple[np.ndarray, ...]) -> pd.DataFrame:
    power, online, start = schedule
    index = pd.MultiIndex.from_product([data.hours, data.units], names=["hour", "unit"])
    frame = pd.DataFrame({
        "power_mw": power.ravel(),
        "online": online.ravel(),
        "start": start.ravel(),
        "available": data.available.ravel(),
        "fuel_cost": (power * data.variable).ravel(),
        "online_cost": (online * data.online_cost).ravel(),
        "start_cost": (start * data.start_cost).ravel(),
    }, index=index).reset_index()
    return frame


def commitments(data: Data, plan: pd.DataFrame) -> pd.DataFrame:
    online = plan.pivot(index="hour", columns="unit", values="online").loc[data.hours, list(data.units)]
    return pd.DataFrame({
        "hour": data.hours,
        "demand_mw": data.demand,
        "required_reserve_mw": data.reserve,
        "available_reserve_mw": online.to_numpy() @ data.maximum - data.demand,
        "selected_units": [" ".join(online.columns[row > 0.5]) for row in online.to_numpy()],
    })


def greedy(data: Data) -> tuple[np.ndarray, ...] | None:
    power, online, start = np.zeros((3, *data.shape))
    previous = data.initial
    dispatch_order = np.argsort(data.variable, kind="stable")

    for t, (demand, reserve) in enumerate(zip(data.demand, data.reserve)):
        scores = data.variable + (data.online_cost + data.start_cost * (1 - previous)) / data.maximum
        total_min, total_max = 0.0, 0.0
        for g in np.argsort(scores, kind="stable"):
            if total_max >= demand + reserve:
                break
            if data.available[t, g] == 0 or total_min + data.minimum[g] > demand:
                continue
            online[t, g] = 1.0
            total_min += data.minimum[g]
            total_max += data.maximum[g]
        if total_max < demand + reserve:
            return None

        power[t] = online[t] * data.minimum
        remaining = demand - total_min
        for g in dispatch_order:
            increase = min(remaining, online[t, g] * (data.maximum[g] - data.minimum[g]))
            power[t, g] += increase
            remaining -= increase
        start[t] = np.maximum(online[t] - previous, 0)
        previous = online[t]
    return power, online, start


def relative_gap(upper: float, lower: float) -> float:
    return 100 * (upper - lower) / abs(lower)


def scaling(params: dict, logs: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    samples, summary = [], []
    for size in params["scale_sizes"]:
        data = from_frames(*instance(size, params["seed"]))
        model = build(data)
        lp_times, mip_times = [], []
        for repeat in range(1, params["scale_repeats"] + 1):
            lp = solve(model, integer=False)
            log = logs / f"solver_scale_{size}.log" if repeat == 1 else None
            mip = solve(model, integer=True, log=log, limit=params["scale_time_limit_s"])
            lp_times.append(lp.seconds)
            mip_times.append(mip.seconds)
            samples.append({
                "generators": size, "repeat": repeat, "lp_status": lp.status,
                "milp_status": mip.status, "lp_s": lp.seconds, "milp_s": mip.seconds,
                "lp_objective": lp.objective, "milp_objective": mip.objective,
                "milp_bound": mip.bound, "branch_gap_pct": mip.gap_pct, "nodes": mip.nodes,
            })
        recent = samples[-params["scale_repeats"]:]
        incumbents = [row["milp_objective"] for row in recent if row["milp_objective"] is not None]
        bounds = [row["milp_bound"] for row in recent if row["milp_bound"] is not None]
        incumbent = min(incumbents, default=None)
        best_bound = max(bounds, default=None)
        lower = max(lp.objective, best_bound) if best_bound is not None else lp.objective
        optimal = any(row["milp_status"] == "optimal" for row in recent)
        summary.append({
            "generators": size, "hours": data.shape[0], "binary_variables": int(model.discrete.sum()),
            "lp_median_s": median(lp_times), "milp_median_s": median(mip_times),
            "lp_objective": lp.objective, "best_incumbent": incumbent, "best_bound": lower,
            "integrality_gap_lower_pct": relative_gap(lower, lp.objective),
            "integrality_gap_upper_pct": relative_gap(incumbent, lp.objective) if incumbent is not None else None,
            "branch_gap_median_pct": median(row["branch_gap_pct"] for row in recent)
            if all(row["branch_gap_pct"] is not None for row in recent) else None,
            "optimal_runs": sum(row["milp_status"] == "optimal" for row in recent),
            "status": "optimal" if optimal else mip.status,
        })
    return pd.DataFrame(samples), pd.DataFrame(summary)
