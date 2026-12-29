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
    and is missing for most recent ones, so it can't be used fairly).
    Retractable roofs are listed only after the game, so until then they
    count as closed as often as they have been lately

The weights are fitted by regressing actual totals on these pre-game
features over the training seasons, like the margin model's weights.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from powerrank.data import Game
from powerrank.models.normal_equations import OffenseDefenseRidge

WEIGHTS_PATH = Path(__file__).with_name("totals_weights.json")
FEATURES = (
    "level", "points", "pace", "off_pass", "off_rush", "def_pass", "def_rush", "indoor", "late_outdoor",
    "qb", "injuries",
)
INDOOR = {"dome", "closed"}
LATE_WEEK = 13
# Home games to look back on for how often a retractable roof is closed.
ROOF_WINDOW = 40
PAIRS = (("off_pts", "def_pts"), ("off_pace", "def_pace"))


class ScoringTracker:
    """Opponent-adjusted points and pace per team, plus the league scoring level."""

    def __init__(self, stats=None, prior_games: float = 16.0, carryover: float = 0.5, window: int = 600):
        # `stats` is the margin model's TeamGameStats, for plays per game.
        # Defaults chosen by cross-validation on 2006-2015 (a flat optimum).
        self.stats = stats
        self.prior_games = prior_games
        self.carryover = carryover
        self.totals: deque[int] = deque(maxlen=window)
        self._total = 0
        # Whether each team's recent home games were indoors.
        self._roofs: dict[str, deque[bool]] = defaultdict(lambda: deque(maxlen=ROOF_WINDOW))
        self._ridge: tuple[OffenseDefenseRidge, ...] = ()
        # Solved only when asked for; None means games were added since.
        self._ratings: dict[str, dict[str, float]] | None = {}

    @property
    def level(self) -> float:
        return self._total / len(self.totals) if len(self.totals) >= 50 else 42.0

    def indoor(self, game: Game) -> float:
        """1 for a dome or closed roof, 0 for outdoors or an open one. If the
        roof isn't listed yet, how often this team's home games are indoors."""
        if game.roof is not None:
            return 1.0 if game.roof in INDOOR else 0.0
        seen = () if game.neutral else self._roofs.get(game.home, ())
        return sum(seen) / len(seen) if seen else 0.0

    def start_season(self, season: int, teams: set[str]) -> None:
        last = self.ratings
        names = sorted(teams)
        prior = {t: {k: self.carryover * last.get(t, {}).get(k, 0.0)
                     for pair in PAIRS for k in pair} for t in names}
        for k in (k for pair in PAIRS for k in pair):
            mean = sum(p[k] for p in prior.values()) / len(prior)
            for p in prior.values():
                p[k] -= mean
        self._ridge = tuple(
            OffenseDefenseRidge(
                names, [prior[t][off] for t in names], [prior[t][dfn] for t in names],
                self.prior_games, self.prior_games,
            )
            for off, dfn in PAIRS
        )
        self._ratings = None

    def update_week(self, games: list[Game]) -> None:
        points, pace = [], []
        for g in games:
            if not g.played:
                continue
            if len(self.totals) == self.totals.maxlen:
                self._total -= self.totals[0]
            self.totals.append(g.home_score + g.away_score)
            self._total += self.totals[-1]
            if g.roof is not None and not g.neutral:
                self._roofs[g.home].append(g.roof in INDOOR)
            plays = self._plays(g)
            for off, dfn, pts in ((g.home, g.away, g.home_score), (g.away, g.home, g.away_score)):
                points.append((off, dfn, 0.0, float(pts), 1.0))
                if off in plays:
                    pace.append((off, dfn, 0.0, plays[off], 1.0))
        for ridge, rows in zip(self._ridge, (points, pace)):
            ridge.add(rows)
        self._ratings = None

    def _plays(self, g: Game) -> dict[str, float]:
        if self.stats is None:
            return {}
        out: dict[str, float] = {}
        for r in self.stats.by_game.get(g.game_id, []):
            if r["kind"] in ("pass", "rush"):
                out[r["offense"]] = out.get(r["offense"], 0.0) + r["plays"]
        return out

    @property
    def ratings(self) -> dict[str, dict[str, float]]:
        if self._ratings is None:
            fitted: dict[str, dict[str, float]] = defaultdict(dict)
            for (off_key, def_key), ridge in zip(PAIRS, self._ridge):
                for t, (off, dfn) in ridge.solve().items():
                    fitted[t][off_key], fitted[t][def_key] = off, dfn
            self._ratings = dict(fitted)
        return self._ratings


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

    indoor = tracker.indoor(game)
    return {
        "level": tracker.level,
        "points": both("off_pts", "def_pts"),
        "pace": both("off_pace", "def_pace"),
        "off_pass": pair("off_pass"),
        "off_rush": pair("off_rush"),
        "def_pass": pair("def_pass"),
        "def_rush": pair("def_rush"),
        "indoor": indoor,
        "late_outdoor": 1.0 - indoor if game.week >= LATE_WEEK else 0.0,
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
    for season, teams, weeks in backtest.group_seasons(played):
        epa.start_season(season, teams)
        tracker.start_season(season, teams)
        for _week, week_games in weeks:
            if season in seasons:
                rows += [(season, features(g, tracker, epa), g.home_score + g.away_score, g) for g in week_games]
            epa.update_week(week_games)
            tracker.update_week(week_games)
    return rows


def replay(tracker: ScoringTracker, games: list[Game]) -> None:
    """Run the tracker through every played game, leaving its current state."""
    from powerrank import backtest

    for season, teams, weeks in backtest.group_seasons([g for g in games if g.played]):
        tracker.start_season(season, teams)
        for _week, week_games in weeks:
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
