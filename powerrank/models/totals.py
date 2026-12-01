"""Total points: how many the two teams will score together.

Combined with the margin model, a total gives a projected score:
home = (total + margin) / 2, away = (total - margin) / 2.

Inputs, all known before kickoff:
  - league scoring level: average total over the last ~600 games, since
    scoring drifts by era
  - points ratings: each offense's points scored and each defense's points
    allowed, opponent-adjusted (ridge, pulled toward last season)
  - pace: offensive plays run / allowed per game, opponent-adjusted the
    same way
  - efficiency: the margin model's per-play offense and defense EPA
  - who's playing: both teams' QB adjustments and injury costs from the
    margin model (a backup QB lowers his team's scoring)
  - roof: dome or closed roof, and outdoor games late in the season (a
    stand-in for cold and wind; actual weather is only recorded after games
    and is missing for most recent ones, so it can't be used fairly)

The weights are fitted by regressing actual totals on these pre-game
features over the training seasons, like the margin model's weights.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

from powerrank.data import Game

WEIGHTS_PATH = Path(__file__).with_name("totals_weights.json")
FEATURES = (
    "level", "points", "pace", "off_pass", "off_rush", "def_pass", "def_rush", "indoor", "late_outdoor",
    "qb", "injuries",
)
INDOOR = {"dome", "closed"}
LATE_WEEK = 13


class ScoringTracker:
    """Opponent-adjusted points and pace per team, plus the league scoring level."""

    def __init__(self, stats=None, prior_games: float = 16.0, carryover: float = 0.5, window: int = 600):
        # `stats` is the margin model's TeamGameStats, for plays per game.
        # Defaults chosen by cross-validation on 2006-2015 (a flat optimum).
        self.stats = stats
        self.prior_games = prior_games
        self.carryover = carryover
        self.totals: deque[float] = deque(maxlen=window)
        self.ratings: dict[str, dict[str, float]] = {}
        self._prior: dict[str, dict[str, float]] = {}
        self._obs: list[tuple[str, str, float, float | None]] = []
        self._teams: list[str] = []

    @property
    def level(self) -> float:
        return float(np.mean(self.totals)) if len(self.totals) >= 50 else 42.0

    def start_season(self, season: int, teams: set[str]) -> None:
        self._teams = sorted(teams)
        prior = {t: {k: self.carryover * self.ratings.get(t, {}).get(k, 0.0)
                     for k in ("off_pts", "def_pts", "off_pace", "def_pace")} for t in self._teams}
        for k in ("off_pts", "def_pts", "off_pace", "def_pace"):
            mean = sum(p[k] for p in prior.values()) / len(prior)
            for p in prior.values():
                p[k] -= mean
        self._prior = prior
        self._obs = []
        self._fit()

    def update_week(self, games: list[Game]) -> None:
        for g in games:
            if not g.played:
                continue
            self.totals.append(g.home_score + g.away_score)
            plays = self._plays(g)
            for off, dfn, pts in ((g.home, g.away, g.home_score), (g.away, g.home, g.away_score)):
                if off in self._prior and dfn in self._prior:
                    self._obs.append((off, dfn, float(pts), plays.get(off)))
        self._fit()

    def _plays(self, g: Game) -> dict[str, float]:
        if self.stats is None:
            return {}
        out: dict[str, float] = {}
        for r in self.stats.by_game.get(g.game_id, []):
            if r["kind"] in ("pass", "rush"):
                out[r["offense"]] = out.get(r["offense"], 0.0) + r["plays"]
        return out

    def _fit(self) -> None:
        teams = self._teams
        n = len(teams)
        index = {t: i for i, t in enumerate(teams)}
        fitted = {t: {} for t in teams}
        for value_idx, (off_key, def_key) in ((2, ("off_pts", "def_pts")), (3, ("off_pace", "def_pace"))):
            obs = [o for o in self._obs if o[value_idx] is not None]
            k = 1 + 2 * n
            penalty = np.full(k, float(self.prior_games))
            penalty[0] = 1e-6
            target = np.concatenate([[0.0], [self._prior[t][off_key] for t in teams], [self._prior[t][def_key] for t in teams]])
            a = np.diag(penalty)
            b = penalty * target
            if obs:
                x = np.zeros((len(obs), k))
                y = np.empty(len(obs))
                for row, o in enumerate(obs):
                    x[row, 0] = 1.0
                    x[row, 1 + index[o[0]]] = 1.0
                    x[row, 1 + n + index[o[1]]] = 1.0
                    y[row] = o[value_idx]
                a = a + x.T @ x
                b = b + x.T @ y
            sol = np.linalg.solve(a, b)
            off = sol[1 : 1 + n] - sol[1 : 1 + n].mean()
            dfn = sol[1 + n :] - sol[1 + n :].mean()
            for t in teams:
                fitted[t][off_key] = float(off[index[t]])
                fitted[t][def_key] = float(dfn[index[t]])
        self.ratings = fitted


def features(game: Game, tracker: ScoringTracker, epa) -> dict[str, float]:
    """Pre-game features for one game's total. `epa` is the margin model,
    in the state it was in before this game."""
    h, a = game.home, game.away
    r = tracker.ratings
    ef = epa._features

    def both(key_off: str, key_def: str) -> float:
        return r[h][key_off] + r[a][key_def] + r[a][key_off] + r[h][key_def]

    def pair(key: str) -> float:
        return ef[h][key] + ef[a][key]

    indoor = 1.0 if game.roof in INDOOR else 0.0
    return {
        "level": tracker.level,
        "points": both("off_pts", "def_pts"),
        "pace": both("off_pace", "def_pace"),
        "off_pass": pair("off_pass"),
        "off_rush": pair("off_rush"),
        "def_pass": pair("def_pass"),
        "def_rush": pair("def_rush"),
        "indoor": indoor,
        "late_outdoor": 1.0 if (not indoor and game.week >= LATE_WEEK) else 0.0,
        "qb": epa.qb_adjustment(h, game.home_qb) + epa.qb_adjustment(a, game.away_qb),
        "injuries": epa.missing(game.season, game.week, h) + epa.missing(game.season, game.week, a),
    }


def collect(epa, tracker: ScoringTracker, games: list[Game], seasons: range) -> list[tuple]:
    """Replay history with the margin model and the tracker together; return
    (season, features, actual total, game) for every game in `seasons`,
    with features as they stood before kickoff."""
    from powerrank import backtest

    rows = []
    played = [g for g in games if g.played and g.season < seasons.stop]
    current = None
    for season, _week, week_games in backtest.group_weeks(played):
        if season != current:
            teams = {t for g in played if g.season == season for t in (g.home, g.away)}
            epa.start_season(season, teams)
            tracker.start_season(season, teams)
            current = season
        if season in seasons:
            rows += [(season, features(g, tracker, epa), g.home_score + g.away_score, g) for g in week_games]
        epa.update_week(week_games)
        tracker.update_week(week_games)
    return rows


def replay(tracker: ScoringTracker, games: list[Game]) -> None:
    """Run the tracker through every played game, leaving its current state."""
    from powerrank import backtest

    played = [g for g in games if g.played]
    current = None
    for season, _week, week_games in backtest.group_weeks(played):
        if season != current:
            tracker.start_season(season, {t for g in played if g.season == season for t in (g.home, g.away)})
            current = season
        tracker.update_week(week_games)


def market_comparison(rows: list[tuple], weights: dict[str, float]) -> dict:
    """Model vs. the market's over/under on games that had one."""
    rs = [r for r in rows if r[3].total_line is not None]
    model = [predict(weights, r[1]) for r in rs]
    side = [np.sign(m - r[3].total_line) * np.sign(r[2] - r[3].total_line) for m, r in zip(model, rs)]
    return {
        "games": len(rs),
        "mae": float(np.mean([abs(m - r[2]) for m, r in zip(model, rs)])),
        "market_mae": float(np.mean([abs(r[3].total_line - r[2]) for r in rs])),
        "over_under": (sum(1 for x in side if x > 0), sum(1 for x in side if x < 0)),
    }


def solve(rows: list[tuple]) -> dict[str, float]:
    """Least squares of actual totals on features, with an intercept.
    Rows are (season, features, total, ...) as `collect` returns them."""
    x = np.array([[1.0, *(r[1][k] for k in FEATURES)] for r in rows])
    y = np.array([r[2] for r in rows])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return dict(zip(("intercept", *FEATURES), beta.tolist()))


def predict(weights: dict[str, float], feats: dict[str, float]) -> float:
    return weights["intercept"] + sum(weights[k] * feats[k] for k in FEATURES)


def cross_validated_mae(rows: list[tuple]) -> float:
    errors = []
    for season in sorted({r[0] for r in rows}):
        w = solve([r for r in rows if r[0] != season])
        errors += [abs(predict(w, r[1]) - r[2]) for r in rows if r[0] == season]
    return float(np.mean(errors))


def load_weights(path: Path = WEIGHTS_PATH) -> dict:
    return json.loads(path.read_text())
