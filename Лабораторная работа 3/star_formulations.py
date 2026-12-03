import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import plan_frame, relative_gap
from src.data_io import from_frames, load
from src.generate_data import instance
from src.model import build
from src.solver import solve
from src.verify import check


def validate(data, model, result, factor):
    if result.values is None:
        return None
    plan = plan_frame(data, model.schedule(result.values))
    checks, _ = check(data, plan, result.objective, factor)
    if not checks.passed.all():
        raise ValueError(f"Недопустимый план при множителе M {factor}.")
    tight, _ = check(data, plan, result.objective)
    if not tight.passed.all():
        raise ValueError("Целочисленный план нарушает ограничения точной модели.")
    return True


def run_case(data, seed, branch_example, factors, repeats, limit, destination):
    count = data.shape[1]
    case_name = f"{count}_seed_{seed}" if branch_example else str(count)
    case = {"generators": count, "seed": seed, "branch_example": branch_example}
    cases = {label: (factor, build(data, factor)) for label, factor in factors.items()}
    relaxations = {}
    for label, (_, model) in cases.items():
        log = destination / f"solver_{case_name}_{label}_lp.log"
        lp = solve(model, integer=False, log=log)
        if lp.status != "optimal" or lp.values is None:
            raise RuntimeError(f"{log.name}: {lp.meaning}")
        relaxations[label] = lp
    if relaxations["loose"].objective > relaxations["tight"].objective + 1e-6:
        raise ValueError("Завышение M не должно усиливать нижнюю границу ЛП.")

    samples = []
    for repeat in range(1, repeats + 1):
        order = list(cases)
        if repeat % 2 == 0:
            order.reverse()
        for label in order:
            factor, model = cases[label]
            log = destination / f"solver_{case_name}_{label}_milp_{repeat}.log"
            result = solve(model, integer=True, log=log, limit=limit)
            if result.status not in {"optimal", "time_limit"}:
                raise RuntimeError(f"{log.name}: {result.meaning}")
            timing = re.search(r"^\s*([0-9.]+) \(Solve\)", log.read_text(encoding="utf-8"), re.M)
            samples.append({
                **case, "formulation": label, "m_multiplier": factor, "repeat": repeat,
                "status": result.status, "lp_objective": relaxations[label].objective,
                "milp_seconds": result.seconds,
                "search_seconds": float(timing[1]) if timing else None,
                "milp_incumbent": result.objective,
                "milp_bound": result.bound, "branch_gap_pct": result.gap_pct, "nodes": result.nodes,
                "verified": validate(data, model, result, factor), "log": log.name,
            })

    table = pd.DataFrame(samples)
    proven = table.loc[table.status == "optimal", "milp_incumbent"]
    if not proven.empty and not np.allclose(proven, proven.iloc[0], atol=1e-6, rtol=0):
        raise ValueError(f"Несовпадение доказанных оптимумов для {count} генераторов.")
    optimum = float(proven.iloc[0]) if not proven.empty else None
    records = []
    for label, subset in table.groupby("formulation", sort=False):
        lower = relaxations[label].objective
        records.append({
            **case, "formulation": label, "m_multiplier": factors[label],
            "lp_objective": lower, "lp_seconds": relaxations[label].seconds,
            "verified_optimum": optimum, "integrality_gap_pct": relative_gap(optimum, lower)
            if optimum is not None else None,
            "milp_median_s": subset.milp_seconds.median(),
            "search_median_s": subset.search_seconds.median() if subset.search_seconds.notna().all() else None,
            "nodes_median": subset.nodes.median(),
            "branch_gap_median_pct": subset.branch_gap_pct.median()
            if subset.branch_gap_pct.notna().all() else None,
            "optimal_runs": int(subset.status.eq("optimal").sum()),
            "repeats": repeats,
        })
    return table, records


def main():
    root = Path(__file__).resolve().parent
    destination = root / "results" / "star_formulations"
    logs = destination / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    base, params = load(root / "data")
    factors = {"tight": 1, "loose": params["loose_m_multiplier"]}
    all_samples, summary = [], []
    seed = params["seed"]
    sizes = params["scale_sizes"]
    cases = [(count, seed, False) for count in sizes]
    cases.append((max(sizes), seed + 2, True))
    for count, case_seed, branch_example in cases:
        data = base if count == base.shape[1] and case_seed == seed else from_frames(*instance(count, case_seed))
        samples, records = run_case(data, case_seed, branch_example, factors, params["scale_repeats"],
                                    params["scale_time_limit_s"], logs)
        all_samples.append(samples)
        summary.extend(records)
    pd.concat(all_samples, ignore_index=True).to_csv(destination / "samples.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(destination / "comparison.csv", index=False)
    print(table[["generators", "seed", "formulation", "integrality_gap_pct", "milp_median_s",
                 "nodes_median", "optimal_runs"]].to_string(index=False))


if __name__ == "__main__":
    main()
