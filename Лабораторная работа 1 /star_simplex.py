from pathlib import Path

import numpy as np
import pandas as pd

from src.data_io import load
from src.model import build
from src.solver import solve

TOLERANCE = 1e-8
SUPPLIERS = ("S2", "S3", "S4", "S5")
DECISIONS = ("x", "y")
PAIR_TOTAL = 10.0


def simplex(cost, matrix, rhs, row_names):
    rows, cols = matrix.shape
    if np.any(rhs < -TOLERANCE):
        raise ValueError("Начальный базис из переменных запаса недопустим.")

    names = (*DECISIONS, *(f"s{i + 1}" for i in range(rows)))
    basis = np.arange(cols, cols + rows)
    tableau = np.vstack([
        np.column_stack([matrix, np.eye(rows), rhs]),
        np.r_[-cost, np.zeros(rows + 1)],
    ])
    history = []

    for iteration in range(1000):
        candidates = np.flatnonzero(tableau[-1, :-1] < -TOLERANCE)
        entering = int(candidates[0]) if candidates.size else None
        leaving = None
        ratios = np.full(rows, np.inf)
        if entering is not None:
            column = tableau[:-1, entering]
            eligible = column > TOLERANCE
            if not eligible.any():
                raise ValueError("Цель не ограничена сверху.")
            ratios[eligible] = tableau[:-1, -1][eligible] / column[eligible]
            tied = np.flatnonzero(np.abs(ratios - ratios.min()) <= TOLERANCE)
            leaving = int(tied[np.argmin(basis[tied])])

        for i, (row_name, values) in enumerate(zip([*row_names, "Z"], tableau)):
            history.append({
                "iteration": iteration,
                "constraint": row_name,
                "basis": names[basis[i]] if i < rows else "Z",
                **dict(zip((*names, "rhs"), values)),
                "ratio": ratios[i] if i < rows and np.isfinite(ratios[i]) else None,
                "entering": names[entering] if entering is not None else None,
                "leaving": names[basis[leaving]] if leaving is not None else None,
            })
        if entering is None:
            solution = np.zeros(rows + cols)
            solution[basis] = tableau[:-1, -1]
            return solution[:cols], float(tableau[-1, -1]), pd.DataFrame(history)

        tableau[leaving] /= tableau[leaving, entering]
        factors = tableau[:, entering].copy()
        factors[leaving] = 0.0
        tableau -= np.outer(factors, tableau[leaving])
        tableau[np.abs(tableau) < TOLERANCE] = 0.0
        basis[leaving] = entering
    raise RuntimeError("Превышено число симплекс-итераций.")


def main():
    root = Path(__file__).resolve().parent
    destination = root / "results" / "star_simplex"
    destination.mkdir(parents=True, exist_ok=True)

    data = load(root / "data")
    packaging = data.packaging.index("P1")
    demand = np.zeros_like(data.demand)
    demand[packaging] = 2 * PAIR_TOTAL
    model = build(data.with_changes(demand=demand), link_tiers=False)
    suppliers = [data.suppliers.index(unit) for unit in SUPPLIERS]
    columns = [model.idx.index((supplier, packaging, 0)) for supplier in suppliers]
    cost = model.c[columns]
    capacity = model.ub[columns]
    restricted = model.A[:, columns]

    initial = np.array([PAIR_TOTAL, PAIR_TOTAL, 0.0, 0.0])
    substitution = np.vstack([-np.eye(2), np.eye(2)])
    savings = -(cost @ substitution)
    labels = [row.name for row in model.rows] + [f"Первая ступень {unit}" for unit in SUPPLIERS]
    full_matrix = np.vstack([restricted, np.eye(len(SUPPLIERS))])
    full_rhs = np.r_[model.b, capacity]
    matrix = full_matrix @ substitution
    rhs = full_rhs - full_matrix @ initial
    nonredundant = np.maximum(matrix, 0) @ np.full(2, PAIR_TOTAL) > rhs + TOLERANCE
    names = ["Перенос S2 -> S4", "Перенос S3 -> S5"]
    names.extend(label for label, keep in zip(labels, nonredundant) if keep)
    compact_matrix = np.vstack([np.eye(2), matrix[nonredundant]])
    compact_rhs = np.r_[np.full(2, PAIR_TOTAL), rhs[nonredundant]]

    point, saved, history = simplex(savings, compact_matrix, compact_rhs, names)
    quantities = initial + substitution @ point
    pair = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    reference = solve(
        cost, np.vstack([restricted, pair, -pair]),
        np.r_[model.b, np.full(2, PAIR_TOTAL), np.full(2, -PAIR_TOTAL)],
        capacity, log=destination / "solver_highs.log", presolve="off",
    )
    if reference.status != "optimal" or reference.x is None:
        raise RuntimeError(reference.meaning)

    own_cost = float(cost @ quantities)
    if (
        np.any(full_matrix @ quantities - full_rhs > TOLERANCE)
        or np.any(quantities < -TOLERANCE)
        or not np.allclose(pair @ quantities, PAIR_TOTAL, atol=TOLERANCE, rtol=0)
        or not np.allclose(quantities, reference.x, atol=1e-6, rtol=0)
        or not np.isclose(own_cost, reference.objective, atol=1e-6, rtol=0)
        or not np.isclose(own_cost, cost @ initial - saved, atol=1e-6, rtol=0)
    ):
        raise RuntimeError("План или цель не совпали с контрольной моделью.")

    history.to_csv(destination / "tableaux.csv", index=False)
    pd.DataFrame({"constraint": names, "x": compact_matrix[:, 0], "y": compact_matrix[:, 1],
                  "rhs": compact_rhs}).to_csv(destination / "constraints.csv", index=False)
    pd.DataFrame({"supplier": SUPPLIERS, "initial_k": initial, "simplex_k": quantities,
                  "highs_k": reference.x, "cost_per_k": cost}).to_csv(destination / "solution.csv", index=False)
    pd.DataFrame([{
        "initial_cost": float(cost @ initial), "savings": saved, "simplex_cost": own_cost,
        "highs_cost": reference.objective, "simplex_pivots": int(history.iteration.max()),
        "highs_iterations": reference.iterations,
        "weighted_defect_pct": float(data.defect[suppliers, packaging] @ quantities / demand[packaging]),
        "verified": True,
    }]).to_csv(destination / "comparison.csv", index=False)
    print(f"Симплекс и HiGHS дали закупку на {own_cost:.2f} руб. Экономия {saved:.2f} руб.")


if __name__ == "__main__":
    main()
