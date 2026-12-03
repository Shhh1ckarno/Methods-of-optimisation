import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import highspy
import numpy as np
import pandas as pd

from src import analysis, plots, verify
from src.data_io import load
from src.generate_data import generate
from src.model import build
from src.solver import Result, solve


def result_row(result: Result) -> dict:
    return {
        "status": result.status, "status_meaning": result.meaning, "objective": result.objective,
        "solve_s": result.seconds, "dual_bound": result.bound, "branch_gap_pct": result.gap_pct,
        "nodes": result.nodes,
    }


def verify_plan(data, frame, objective, destination, multiplier=1.0, integer=True) -> None:
    frame.to_csv(destination, index=False)
    checked = pd.read_csv(destination)
    table, _ = verify.check(data, checked, objective, multiplier, integer)
    check_name = "verification.csv" if destination.name == "solution.csv" else destination.stem + "_verification.csv"
    table.to_csv(destination.with_name(check_name), index=False)
    if not table.passed.all():
        raise ValueError(f"{destination.name}: независимая проверка не пройдена.")


def solve_required(model, integer, log) -> Result:
    result = solve(model, integer=integer, log=log)
    if result.status != "optimal" or result.values is None:
        raise RuntimeError(f"{log.stem}: {result.meaning}")
    return result


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path, results = root / "data", root / "results"
    logs, scenario_path, figures = (results / name for name in ("logs", "scenarios", "figures"))
    for directory in (logs, scenario_path, figures):
        directory.mkdir(parents=True, exist_ok=True)
    generate(data_path)
    data, params = load(data_path)

    mix = analysis.scenarios(data, params)
    schedules, runs, rows, hourly = {}, {}, [], []
    for name, scenario in mix.items():
        model = build(scenario)
        result = solve_required(model, True, logs / f"solver_{name}.log")
        frame = analysis.plan_frame(scenario, model.schedule(result.values))
        verify_plan(scenario, frame, result.objective,
                    results / "solution.csv" if name == "base" else scenario_path / f"{name}_solution.csv")
        commitment = analysis.commitments(scenario, frame)
        commitment.insert(0, "scenario", name)
        hourly.append(commitment)
        schedules[name] = frame
        runs[name] = result
        rows.append({
            "scenario": name, **result_row(result), "peak_mw": float(scenario.demand.max()),
            "starts": int(round(frame.start.sum())),
            "unit_hours": int(round(frame.online.sum())),
            "selected_units": " ".join(unit for unit in scenario.units
                                       if (frame.loc[frame.unit == unit, "online"] > 0.5).any()),
        })
    scenario_table = pd.DataFrame(rows)
    scenario_table["delta_vs_base"] = scenario_table.objective - scenario_table.objective.iloc[0]
    scenario_table.to_csv(results / "scenarios.csv", index=False)
    pd.concat(hourly, ignore_index=True).to_csv(scenario_path / "commitments.csv", index=False)

    base = result_row(runs["base"])
    base_cost = base["objective"]
    tight = build(data)
    lp = solve_required(tight, False, logs / "solver_lp.log")
    relaxed = analysis.plan_frame(data, tight.schedule(lp.values))
    verify_plan(data, relaxed, lp.objective, results / "lp_solution.csv", integer=False)
    fraction = relaxed.online.between(1e-6, 1 - 1e-6)
    relaxed.loc[fraction, ["hour", "unit", "power_mw", "online", "start"]].to_csv(
        results / "fractional_commitments.csv", index=False,
    )

    multiplier = params["loose_m_multiplier"]
    loose = build(data, multiplier)
    loose_lp = solve_required(loose, False, logs / "solver_loose_lp.log")
    loose_mip = solve_required(loose, True, logs / "solver_loose_milp.log")
    weak_relaxation = analysis.plan_frame(data, loose.schedule(loose_lp.values))
    verify_plan(data, weak_relaxation, loose_lp.objective, results / "loose_lp_solution.csv",
                multiplier, integer=False)
    weak_violation = weak_relaxation.power_mw.to_numpy() - (
        np.tile(data.maximum, data.shape[0]) * weak_relaxation.online.to_numpy()
    )
    weak_relaxation.assign(tight_link_violation_mw=np.maximum(weak_violation, 0)).loc[
        weak_violation > 1e-6, ["hour", "unit", "power_mw", "online", "tight_link_violation_mw"]
    ].to_csv(results / "loose_link_violations.csv", index=False)
    if not np.isclose(loose_mip.objective, base_cost, rtol=0, atol=1e-6):
        raise ValueError("Эквивалентные MILP дали разные значения цели.")
    verify_plan(data, analysis.plan_frame(data, loose.schedule(loose_mip.values)), loose_mip.objective,
                results / "loose_solution.csv", multiplier)
    comparison = []
    for label, factor, relaxation, milp in [
        ("tight", 1, lp, base), ("loose", multiplier, loose_lp, result_row(loose_mip)),
    ]:
        comparison.append({
            "formulation": label, "m_multiplier": factor, "lp_objective": relaxation.objective,
            "lp_s": relaxation.seconds, "integrality_gap_pct": analysis.relative_gap(
                milp["objective"], relaxation.objective,
            ), **milp,
        })
    pd.DataFrame(comparison).to_csv(results / "big_m.csv", index=False)

    greedy_times = []
    for _ in range(20):
        start = perf_counter()
        heuristic = analysis.greedy(data)
        greedy_times.append(perf_counter() - start)
    if heuristic is None:
        raise ValueError("Жадный алгоритм не нашел допустимый план для базового набора.")
    frame = analysis.plan_frame(data, heuristic)
    greedy_cost = float(frame[["fuel_cost", "online_cost", "start_cost"]].to_numpy().sum())
    verify_plan(data, frame, greedy_cost, results / "greedy_solution.csv")
    comparison = [
        {"method": "lp", "objective": lp.objective, "seconds": lp.seconds, "gap_vs_milp_pct": None},
        {"method": "milp", "objective": base_cost, "seconds": base["solve_s"], "gap_vs_milp_pct": 0.0},
        {"method": "greedy", "objective": greedy_cost, "seconds": median(greedy_times),
         "gap_vs_milp_pct": analysis.relative_gap(greedy_cost, base_cost)},
    ]
    pd.DataFrame(comparison).to_csv(results / "comparison.csv", index=False)

    samples, scale = analysis.scaling(params, logs)
    samples.to_csv(results / "scaling_samples.csv", index=False)
    scale.to_csv(results / "scaling.csv", index=False)
    plots.dispatch(schedules["base"], figures / "dispatch.png")
    plots.commitments(schedules, figures / "commitments.png")
    plots.scaling(scale, figures / "scaling.png")

    summary = {
        "variant": params["variant"], "seed": params["seed"],
        "lp_objective": lp.objective, "milp_objective": base_cost,
        "integrality_gap_pct": analysis.relative_gap(base_cost, lp.objective),
        "branch_gap_pct": base["branch_gap_pct"], "greedy_objective": greedy_cost,
        "greedy_gap_pct": analysis.relative_gap(greedy_cost, base_cost),
        "loose_lp_objective": loose_lp.objective, "loose_integrality_gap_pct": analysis.relative_gap(
            loose_mip.objective, loose_lp.objective,
        ),
        "fractional_online_cells": int(fraction.sum()),
        "python": platform.python_version(), "highs": highspy.Highs().version(),
    }
    output = json.dumps(summary, indent=2)
    (results / "summary.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
