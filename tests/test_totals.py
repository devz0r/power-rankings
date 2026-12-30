import itertools
from dataclasses import replace

import pytest

from powerrank.data import Game
from powerrank.models import totals as T

OFFENSE = {"AAA": 7.0, "BBB": 2.0, "CCC": -3.0, "DDD": -6.0}  # points scored above average
DEFENSE = {"AAA": -4.0, "BBB": 0.0, "CCC": 1.0, "DDD": 3.0}  # points allowed above average


def season(base: float = 22.0) -> list[Game]:
    games = []
    for i, (home, away) in enumerate(itertools.permutations(sorted(OFFENSE), 2)):
        games.append(Game(
            game_id=f"g{i}", season=2020, week=i // 2 + 1, game_type="REG", home=home, away=away,
            neutral=False, gameday=None,
            home_score=round(base + OFFENSE[home] + DEFENSE[away]),
            away_score=round(base + OFFENSE[away] + DEFENSE[home]),
            spread_line=0.0, roof="dome" if home == "AAA" else "outdoors", total_line=44.0,
        ))
    return games


def test_tracker_recovers_points_scored_and_allowed():
    tracker = T.ScoringTracker(prior_games=0.01, carryover=0.0)
    T.replay(tracker, season())
    for team in OFFENSE:
        assert tracker.ratings[team]["off_pts"] == pytest.approx(OFFENSE[team] - sum(OFFENSE.values()) / 4, abs=0.6)
        assert tracker.ratings[team]["def_pts"] == pytest.approx(DEFENSE[team] - sum(DEFENSE.values()) / 4, abs=0.6)


def test_ratings_carry_over_to_the_right_teams_when_the_league_grows():
    tracker = T.ScoringTracker(prior_games=0.01, carryover=0.5)
    T.replay(tracker, season())
    before = {t: r["off_pts"] for t, r in tracker.ratings.items()}
    tracker.update_week(season()[:1])  # leaves the ratings unsolved
    tracker.start_season(2021, {*OFFENSE, "AAB"})
    assert tracker.ratings["AAB"]["off_pts"] == pytest.approx(0.0, abs=0.1)
    for team in OFFENSE:
        assert tracker.ratings[team]["off_pts"] == pytest.approx(before[team] / 2, abs=0.2)


def test_level_uses_only_the_latest_games():
    tracker = T.ScoringTracker(window=60)
    old = [replace(g, home_score=50, away_score=50) for g in season() * 5]
    new = [replace(g, home_score=20, away_score=10) for g in season() * 5]
    T.replay(tracker, old)
    tracker.update_week(new)
    assert tracker.level == 30.0


def test_level_follows_recent_scoring():
    tracker = T.ScoringTracker()
    T.replay(tracker, season(base=22.0) * 5)
    assert tracker.level == pytest.approx(44.0, abs=1.0)


class FakeEpa:
    """Stands in for the margin model: flat efficiency, a QB edge for AAA."""

    _features = {t: {"off_pass": 0.0, "off_rush": 0.0, "def_pass": 0.0, "def_rush": 0.0} for t in OFFENSE}

    def qb_adjustment(self, team, qb):
        return 0.1 if team == "AAA" else 0.0

    def missing(self, season, week, team):
        return 0.0


def test_features_describe_the_matchup():
    tracker = T.ScoringTracker(prior_games=0.01, carryover=0.0)
    games = season()
    T.replay(tracker, games)
    high = next(g for g in games if g.home == "AAA" and g.away == "BBB")  # two good offenses, AAA dome
    low = next(g for g in games if g.home == "DDD" and g.away == "CCC")
    fh, fl = T.features(high, tracker, FakeEpa()), T.features(low, tracker, FakeEpa())
    assert set(fh) == set(T.FEATURES)
    assert fh["indoor"] == 1.0 and fl["indoor"] == 0.0
    assert fh["qb"] == pytest.approx(0.1)


def test_solve_and_predict_round_trip():
    rows = [(2020, {k: float(i % 7) if k == "points" else 0.0 for k in T.FEATURES}, 40.0 + 2 * (i % 7), None)
            for i in range(50)]
    weights = T.solve(rows)
    assert weights["points"] == pytest.approx(2.0)
    assert T.predict(weights, rows[3][1]) == pytest.approx(rows[3][2])


def test_unlisted_roof_counts_as_closed_as_often_as_it_has_been():
    tracker = T.ScoringTracker()
    home = [g for g in season() if g.home == "BBB"]
    tracker.start_season(2020, set(OFFENSE))
    tracker.update_week([replace(home[0], roof="closed"), replace(home[1], roof="closed"),
                         replace(home[2], roof="closed"), replace(home[0], roof="open")])
    upcoming = replace(home[0], roof=None, home_score=None, away_score=None, week=T.LATE_WEEK)
    f = T.features(upcoming, tracker, FakeEpa())
    assert (f["indoor"], f["late_outdoor"]) == (0.75, 0.25)
    # A listed roof wins, and a neutral site says nothing about the home team's stadium.
    assert T.features(replace(upcoming, roof="open"), tracker, FakeEpa())["indoor"] == 0.0
    assert T.features(replace(upcoming, neutral=True), tracker, FakeEpa())["indoor"] == 0.0
