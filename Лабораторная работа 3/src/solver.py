from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import highspy
import numpy as np

from .model import Model

STATUS = {
    highspy.HighsModelStatus.kOptimal: ("optimal", "Оптимальность доказана."),
    highspy.HighsModelStatus.kInfeasible: ("infeasible", "Допустимый план отсутствует."),
    highspy.HighsModelStatus.kUnbounded: ("unbounded", "Цель не ограничена снизу."),
    highspy.HighsModelStatus.kUnboundedOrInfeasible: (
        "infeasible_or_unbounded", "Требуется различить несовместность и неограниченность.",
    ),
    highspy.HighsModelStatus.kTimeLimit: ("time_limit", "Исчерпан лимит времени."),
}


@dataclass(frozen=True)
class Result:
    status: str
    meaning: str
    objective: float | None
    values: np.ndarray | None
    seconds: float
    bound: float | None
    gap_pct: float | None
    nodes: int | None


def solve(model: Model, integer: bool, log: Path | None = None, limit: float | None = None) -> Result:
    lp = highspy.HighsLp()
    lp.num_col_ = len(model.costs)
    lp.num_row_ = len(model.lower)
    lp.col_cost_ = model.costs
    lp.col_lower_ = np.zeros(lp.num_col_)
    lp.col_upper_ = model.bounds
    lp.row_lower_ = model.lower
    lp.row_upper_ = model.upper
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = model.starts
    lp.a_matrix_.index_ = model.columns
    lp.a_matrix_.value_ = model.values
    if integer:
        lp.integrality_ = [
            highspy.HighsVarType.kInteger if discrete else highspy.HighsVarType.kContinuous
            for discrete in model.discrete
        ]

    solver = highspy.Highs()
    solver.setOptionValue("log_to_console", False)
    solver.setOptionValue("output_flag", log is not None)
    if log is not None:
        log.unlink(missing_ok=True)
        solver.setOptionValue("log_file", str(log))
    solver.setOptionValue("threads", 1)
    solver.setOptionValue("presolve", "on")
    solver.setOptionValue("random_seed", 10101)
    solver.setOptionValue("mip_rel_gap", 0.0)
    solver.setOptionValue("mip_abs_gap", 0.0)
    if not integer:
        solver.setOptionValue("solver", "simplex")
    if limit is not None:
        solver.setOptionValue("time_limit", limit)
    if solver.passModel(lp) == highspy.HighsStatus.kError:
        raise RuntimeError("HiGHS отклонил модель.")

    start = perf_counter()
    if solver.run() == highspy.HighsStatus.kError:
        raise RuntimeError("Ошибка выполнения HiGHS.")
    elapsed = perf_counter() - start
    info = solver.getInfo()
    code = solver.getModelStatus()
    status, meaning = STATUS.get(code, ("other", solver.modelStatusToString(code)))
    feasible = info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
    values = np.asarray(solver.getSolution().col_value) if feasible else None
    objective = float(info.objective_function_value) if feasible else None
    bound = float(info.mip_dual_bound) if integer and np.isfinite(info.mip_dual_bound) else None
    gap = float(info.mip_gap * 100) if integer and feasible and np.isfinite(info.mip_gap) else None
    nodes = int(info.mip_node_count) if integer and info.mip_node_count >= 0 else None
    return Result(status, meaning, objective, values, elapsed, bound, gap, nodes)
