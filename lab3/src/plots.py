from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = ["#263b5e", "#42818b", "#d8893f", "#9d545d"]
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
})


def dispatch(plan: pd.DataFrame, path: Path) -> None:
    matrix = plan.pivot(index="hour", columns="unit", values="power_mw")
    fig, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
    bottom = np.zeros(len(matrix))
    for unit, color in zip(matrix.columns, COLORS):
        axis.bar(matrix.index, matrix[unit], bottom=bottom, color=color, label=unit, width=0.76)
        bottom += matrix[unit].to_numpy()
    axis.set(title="Базовый почасовой план MILP", xlabel="Час", ylabel="Мощность, МВт",
             xticks=matrix.index)
    axis.legend(loc="upper left", ncol=4, frameon=False)
    axis.set_ylim(0, bottom.max() * 1.16)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def commitments(plans: dict[str, pd.DataFrame], path: Path) -> None:
    labels = {"base": "Базовый", "shortage": "Дефицитный", "stress": "Стрессовый"}
    fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True, layout="constrained")
    for (scenario, plan), axis in zip(plans.items(), axes):
        online = plan.pivot(index="unit", columns="hour", values="online")
        for y, unit in enumerate(online.index):
            on = online.loc[unit].to_numpy() > 0.5
            axis.barh(y, np.ones(on.sum()), left=online.columns[on] - 0.5,
                      height=0.66, align="center", color=COLORS[y])
        axis.set(title=labels[scenario], yticks=range(len(online)), yticklabels=online.index,
                 xlim=(0.5, len(online.columns) + 0.5))
        axis.invert_yaxis()
        axis.grid(axis="y", visible=False)
    axes[-1].set(xlabel="Час", xticks=online.columns)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def scaling(table: pd.DataFrame, path: Path) -> None:
    fig, (time_axis, gap_axis) = plt.subplots(1, 2, figsize=(9.2, 3.65), layout="constrained")
    sizes = table.generators
    time_axis.semilogy(sizes, table.lp_median_s, "o-", color=COLORS[1], label="ЛП")
    time_axis.semilogy(sizes, table.milp_median_s, "o-", color=COLORS[0], label="MILP")
    time_axis.set(title="Время по размеру задачи", xlabel="Число генераторов", ylabel="Медиана, с", xticks=sizes)
    time_axis.legend(frameon=False)
    x = table.milp_median_s
    lower = table.integrality_gap_lower_pct
    upper = table.integrality_gap_upper_pct
    gap_axis.semilogx(x, upper, "o-", color=COLORS[0])
    gap_axis.vlines(x, lower, upper, color=COLORS[0])
    for seconds, gap, count in zip(x, upper, sizes):
        if pd.notna(gap):
            gap_axis.annotate(str(count), (seconds, gap), xytext=(3, 6), textcoords="offset points")
    gap_axis.set(title="Время MILP и интегральный зазор", xlabel="Медиана времени MILP, с",
                 ylabel="Зазор к ЛП, %")
    gap_axis.margins(x=0.14, y=0.20)
    fig.savefig(path, dpi=160)
    plt.close(fig)
