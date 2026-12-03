from dataclasses import dataclass

import numpy as np

from .data_io import Data


@dataclass(frozen=True)
class Model:
    costs: np.ndarray
    bounds: np.ndarray
    discrete: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    starts: np.ndarray
    columns: np.ndarray
    values: np.ndarray
    shape: tuple[int, int]

    def schedule(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return tuple(part.reshape(self.shape) for part in np.split(values, 3))


def build(data: Data, multiplier: float = 1.0) -> Model:
    periods, units = data.shape
    power, online, start = np.arange(3 * periods * units).reshape(3, periods, units)
    lower, upper, starts, columns, values = [], [], [0], [], []

    def row(coefficients, low=-np.inf, high=np.inf):
        lower.append(low)
        upper.append(high)
        columns.extend(col for col, _ in coefficients)
        values.extend(value for _, value in coefficients)
        starts.append(len(columns))

    for t in range(periods):
        row([(col, 1.0) for col in power[t]], data.demand[t], data.demand[t])
        row(list(zip(online[t], data.maximum)), data.demand[t] + data.reserve[t])
        for g in range(units):
            p, u, z = power[t, g], online[t, g], start[t, g]
            row([(p, 1.0), (u, -data.maximum[g] * multiplier)], high=0.0)
            row([(p, 1.0), (u, -data.minimum[g])], low=0.0)
            row([(z, 1.0), (u, -1.0)], high=0.0)
            if t == 0:
                row([(z, 1.0), (u, -1.0)], low=-data.initial[g])
                row([(z, 1.0)], high=1.0 - data.initial[g])
            else:
                previous = online[t - 1, g]
                row([(z, 1.0), (u, -1.0), (previous, 1.0)], low=0.0)
                row([(z, 1.0), (previous, 1.0)], high=1.0)

    size = periods * units
    return Model(
        np.tile(np.vstack([data.variable, data.online_cost, data.start_cost])[:, None, :],
                (1, periods, 1)).reshape(-1),
        np.r_[np.tile(data.maximum, periods), data.available.ravel(), np.ones(size)],
        np.r_[np.zeros(size, dtype=bool), np.ones(2 * size, dtype=bool)],
        np.asarray(lower), np.asarray(upper), np.asarray(starts, dtype=np.int32),
        np.asarray(columns, dtype=np.int32), np.asarray(values), data.shape,
    )
