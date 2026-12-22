"""Offense/defense ridge regression that grows one week at a time.

    value = league mean + home edge * side + offense[o] + defense[d]

Each team is pulled toward a prior with a given strength. Only the sums the
solution needs are kept, so adding a week costs the same in December as in
September instead of rebuilding the whole season's equations.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

# Just enough to keep the mean and home edge solvable before any games.
FREE_PENALTY = 1e-6


class OffenseDefenseRidge:
    def __init__(
        self, teams: list[str], prior_off: list[float], prior_def: list[float], strength_off: float, strength_def: float
    ):
        n = len(teams)
        self.teams = teams
        self._offense = {t: 2 + i for i, t in enumerate(teams)}
        self._defense = {t: 2 + n + i for i, t in enumerate(teams)}
        # Unknowns: [mean, home edge, offense x n, defense x n].
        penalty = np.concatenate([[FREE_PENALTY] * 2, np.full(n, float(strength_off)), np.full(n, float(strength_def))])
        self._penalty = np.diag(penalty)
        self._pull = penalty * np.concatenate([[0.0, 0.0], prior_off, prior_def])
        self._xx = np.zeros((len(penalty), len(penalty)))
        self._xy = np.zeros(len(penalty))

    def fade(self, factor: float) -> None:
        """Multiply the weight of everything added so far."""
        self._xx *= factor
        self._xy *= factor

    def add(self, observations: Iterable[tuple[str, str, float, float, float]]) -> None:
        """Absorb (offense, defense, side, value, weight) rows."""
        rows = list(observations)
        if not rows:
            return
        offense, defense, side, value, weight = zip(*rows)
        x = np.zeros((len(rows), len(self._xy)))
        at = np.arange(len(rows))
        x[:, 0] = 1.0
        x[:, 1] = side
        x[at, [self._offense[t] for t in offense]] = 1.0
        x[at, [self._defense[t] for t in defense]] = 1.0
        weighted = x.T * np.array(weight, dtype=float)
        self._xx += weighted @ x
        self._xy += weighted @ np.array(value, dtype=float)

    def solve(self) -> dict[str, tuple[float, float]]:
        """Each team's (offense, defense), centered on the league average."""
        solution = np.linalg.solve(self._penalty + self._xx, self._pull + self._xy)
        off, dfn = np.split(solution[2:], 2)
        return dict(zip(self.teams, zip((off - off.mean()).tolist(), (dfn - dfn.mean()).tolist())))
