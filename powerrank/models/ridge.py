"""Opponent-adjusted point differential, solved for all teams at once.

Each game says: home_margin - home_field = rating[home] - rating[away].
Ratings are the least-squares fit to this season's games, pulled toward a
prior (a fraction of last season's final rating). The pull is worth
`prior_games` games of evidence, so it dominates in September and fades as the
season fills in. Blowouts are capped so a 45-point win counts like a 28-point one.
"""

from __future__ import annotations

import numpy as np

from powerrank.data import Game
from powerrank.models.base import RatingModel


class RidgeMarginModel(RatingModel):
    name = "ridge"

    def __init__(
        self,
        prior_games: float = 8.0,
        carryover: float = 0.6,
        margin_cap: float = 28.0,
        half_life: float | None = None,
    ):
        super().__init__()
        self.prior_games = prior_games
        self.carryover = carryover
        self.margin_cap = margin_cap
        # Weeks after which a game counts half as much; None means no decay.
        self.half_life = half_life
        self._ratings: dict[str, float] = {}
        self._prior: dict[str, float] = {}
        self._start_equations()

    def start_season(self, season: int, teams: set[str]) -> None:
        prior = {t: self.carryover * self._ratings.get(t, 0.0) for t in teams}
        mean = sum(prior.values()) / len(prior)
        self._prior = {t: p - mean for t, p in prior.items()}
        self._ratings = dict(self._prior)
        self._start_equations()

    def _start_equations(self) -> None:
        """Sums over the season's games that the fit needs. Home games are kept
        apart from margins because the home-field estimate moves every week and
        applies to all of the season's games."""
        self._index = {t: i for i, t in enumerate(sorted(self._prior))}
        n = len(self._index)
        self._xx, self._x_margin, self._x_home = np.zeros((n, n)), np.zeros(n), np.zeros(n)

    def set_prior(self, prior: dict[str, float], prior_games: float) -> None:
        """Replace the start-of-season prior (call right after start_season)."""
        mean = sum(prior.values()) / len(prior)
        self._prior = {t: prior[t] - mean for t in self._prior}
        self._ratings = dict(self._prior)
        self.prior_games = prior_games

    def update_week(self, games: list[Game]) -> None:
        for g in games:
            self.hfa.update(g)
        if self.half_life:
            fade = 0.5 ** (1 / self.half_life)
            self._xx, self._x_margin, self._x_home = self._xx * fade, self._x_margin * fade, self._x_home * fade
        for g in games:
            h, a = self._index[g.home], self._index[g.away]
            self._xx[[h, a], [h, a]] += 1.0
            self._xx[[h, a], [a, h]] -= 1.0
            margin = max(-self.margin_cap, min(self.margin_cap, g.home_margin))
            self._x_margin[h] += margin
            self._x_margin[a] -= margin
            if not g.neutral:
                self._x_home[h] += 1.0
                self._x_home[a] -= 1.0
        self._fit()

    def ratings(self) -> dict[str, float]:
        return dict(self._ratings)

    def _fit(self) -> None:
        # Each team's prior counts as `prior_games` games of evidence; a game's
        # weight in the normal equations is 1 per team involved.
        lam = self.prior_games
        prior = np.array([self._prior[t] for t in self._index])
        xy = self._x_margin - self.hfa.value * self._x_home
        solution = np.linalg.solve(self._xx + lam * np.eye(len(prior)), xy + lam * prior)
        solution -= solution.mean()
        self._ratings = dict(zip(self._index, solution.tolist()))
