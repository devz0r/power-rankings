from powerrank import track
from powerrank.data import Game
from powerrank.report import starter_warning


def game(score=None, line=3.0):
    return Game(game_id="g", season=2026, week=16, game_type="REG", home="DAL", away="JAX", neutral=False,
                gameday="2026-12-27", gametime="20:20", home_score=score and score[0], away_score=score and score[1],
                spread_line=line, total_line=45.0)


def report(generated, line):
    return {"season": 2026, "next_week": 16, "generated": generated, "games": [
        {"home": "DAL", "away": "JAX", "model_line": line, "market_line": 1.0, "home_win_probability": 0.5}]}


def test_later_runs_replace_a_prediction_only_until_kickoff():
    rows = track.update([], report("2026-12-22T15:00:00+00:00", -5.0), [game()])
    rows = track.update(rows, report("2026-12-26T15:00:00+00:00", -4.0), [game()])
    assert rows[0]["model_line"] == -4.0
    # 20:20 Eastern is 01:20 UTC the next day.
    rows = track.update(rows, report("2026-12-28T01:19:00+00:00", -3.0), [game()])
    assert rows[0]["model_line"] == -3.0
    rows = track.update(rows, report("2026-12-28T01:21:00+00:00", 9.0), [game()])
    assert rows[0]["model_line"] == -3.0


def test_finished_games_get_the_score_and_closing_line():
    rows = track.update([], report("2026-12-22T15:00:00+00:00", -5.0), [game()])
    rows = track.update(rows, report("2026-12-29T15:00:00+00:00", 9.0), [game((20, 27), line=-2.5)])
    assert (rows[0]["home_score"], rows[0]["away_score"]) == (20, 27)
    assert rows[0]["market_line"] == -2.5 and rows[0]["model_line"] == -5.0


def test_history_survives_a_round_trip(tmp_path):
    rows = track.update([], report("2026-12-22T15:00:00+00:00", -5.0), [game()])
    track.save(tmp_path / "h.json", rows)
    assert track.load(tmp_path / "h.json") == rows
    assert track.load(tmp_path / "missing.json") == []


def test_starter_warning():
    # The real misses: Lawrence wrongly out (JAX at DAL), Hurts wrongly in (DAL at PHI).
    assert starter_warning(-0.3, -3.5, 0.0, -4.2)
    assert starter_warning(2.1, -4.5, 0.4, 0.0)
    assert starter_warning(-4.9, -3.5, 0.0, 0.0) is None
    assert starter_warning(3.0, None, -5.0, 0.0) is None
