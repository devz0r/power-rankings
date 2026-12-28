from dataclasses import replace

import itertools
from types import SimpleNamespace

import pytest

from powerrank import market, report, resume, tiers, uncertainty
from powerrank.data import Game
from powerrank.simulate import simulate
from powerrank.teams import Team


def game(i: int, home: str, away: str, week: int = 1, margin: int | None = None, spread: float | None = None) -> Game:
    played = margin is not None
    return Game(
        game_id=f"g{i}", season=2026, week=week, game_type="REG", home=home, away=away, neutral=False,
        gameday=None, home_score=(20 + max(margin, 0)) if played else None,
        away_score=(20 + max(-margin, 0)) if played else None, spread_line=spread,
    )


def test_natural_breaks_split_at_the_gaps():
    ratings = {"a": 9.0, "b": 8.5, "c": 3.0, "d": 2.8, "e": 2.5, "f": -6.0, "g": -6.5}
    labels = tiers.natural_breaks(list(ratings.values()), 3)
    assert labels == [0, 0, 1, 1, 1, 2, 2]


def test_tiers_use_letters_from_the_top():
    ratings = {f"t{i}": float(i * i) for i in range(10)}
    assigned = tiers.assign(ratings)
    assert assigned["t9"] == "S"
    assert assigned["t0"] == "F"


def faced(games, ratings):
    """Every team at its listed rating in every game."""
    return {(g.game_id, t): ratings[t] for g in games for t in (g.home, g.away)}


def test_strength_of_record_rewards_tougher_wins():
    ratings = {"us": 0.0, "strong": 6.0, "weak": -6.0}
    vs_strong = [game(i, "us", "strong", week=i + 1, margin=3) for i in range(3)]
    vs_weak = [game(i, "us", "weak", week=i + 1, margin=3) for i in range(3)]
    tough = resume.strength_of_record("us", vs_strong, faced(vs_strong, ratings), hfa=0.0, reference=2.0)
    easy = resume.strength_of_record("us", vs_weak, faced(vs_weak, ratings), hfa=0.0, reference=2.0)
    assert tough < easy  # a typical playoff team would rarely go 3-0 against strong teams


def test_strength_of_record_coin_flip():
    ratings = {"us": 0.0, "them": 0.0}
    won, lost = [game(0, "us", "them", margin=1)], [game(0, "us", "them", margin=-1)]
    assert resume.strength_of_record("us", won, faced(won, ratings), 0.0, 0.0) == pytest.approx(0.5)
    assert resume.strength_of_record("us", lost, faced(lost, ratings), 0.0, 0.0) == pytest.approx(1.0)


def test_notable_results():
    ratings = {"us": 0.0, "good": 5.0, "bad": -5.0, "meh": 0.0}
    played = [game(0, "us", "good", margin=7), game(1, "us", "bad", week=2, margin=-3), game(2, "meh", "us", week=3, margin=-10)]
    notable = resume.notable_results("us", played, faced(played, ratings))
    assert notable["best_win"]["opponent"] == "good"
    assert notable["worst_loss"]["opponent"] == "bad"


def test_opponents_are_judged_as_fielded_that_day():
    # Same opponent twice: once with its starter (+5), once with a backup (-3).
    played = [game(0, "us", "them", margin=3), game(1, "us", "them", week=2, margin=3)]
    strength = {("g0", "them"): 5.0, ("g1", "them"): -3.0, ("g0", "us"): 0.0, ("g1", "us"): 0.0}
    best = resume.notable_results("us", played, strength)["best_win"]
    assert best["week"] == 1 and best["opponent_rating"] == 5.0
    # Beating the full-strength version is harder for a reference team to match.
    only_starter = resume.strength_of_record("us", played[:1], strength, 0.0, 0.0)
    only_backup = resume.strength_of_record("us", played[1:], strength, 0.0, 0.0)
    assert only_starter < only_backup


def test_market_ratings_recover_spreads():
    truth = {"a": 6.0, "b": 2.0, "c": -2.0, "d": -6.0}
    games = [
        game(i, h, a, week=1 + i // 2, spread=truth[h] - truth[a] + 1.5)
        for i, (h, a) in enumerate(itertools.permutations(truth, 2))
    ]
    ratings, hfa = market.implied_ratings(games, latest_week=6)
    assert hfa == pytest.approx(1.5, abs=0.05)
    for t, r in truth.items():
        assert ratings[t] == pytest.approx(r, rel=0.03)  # the token prior shrinks ~2% here


def test_rating_sd_lookup():
    calibration = {"game_sd": 13.5, "rating_sd": [[1, 1, 4.3], [2, 6, 3.9], [7, 99, 3.7]]}
    assert uncertainty.rating_sd(calibration, 1) == 4.3
    assert uncertainty.rating_sd(calibration, 4) == 3.9
    assert uncertainty.rating_sd(calibration, 30) == 3.7


def league() -> dict[str, Team]:
    teams = {}
    for conf in ("AFC", "NFC"):
        for d in ("East", "North", "South", "West"):
            for k in range(4):
                abbr = f"{conf[0]}{d[0]}{k}"
                teams[abbr] = Team(abbr, abbr, abbr, conf, f"{conf} {d}", "#000", "#fff", "")
    return teams


def test_simulation_odds_add_up():
    teams = league()
    abbrs = sorted(teams)
    remaining = [(game(i, abbrs[i % 32], abbrs[(i * 7 + 3) % 32], week=1 + i // 16), 0.0) for i in range(64)]
    remaining = [(g, m) for g, m in remaining if g.home != g.away]
    odds = simulate(teams, [], remaining, dict.fromkeys(teams, 0.0), 3.0, 13.5, 2.0, n_sims=500)
    assert sum(odds.playoffs.values()) == pytest.approx(14)
    assert sum(odds.division.values()) == pytest.approx(8)
    assert sum(odds.bye.values()) == pytest.approx(2)
    assert sum(odds.conference.values()) == pytest.approx(2)
    assert sum(odds.super_bowl.values()) == pytest.approx(1)


def test_simulation_respects_played_results():
    teams = league()
    abbrs = sorted(teams)
    # AE0 beats everyone in its conference; nothing left to play.
    afc = [t for t in abbrs if teams[t].conference == "AFC" and t != "AE0"]
    played = [game(i, "AE0", t, week=i + 1, margin=10) for i, t in enumerate(afc)]
    odds = simulate(teams, played, [], dict.fromkeys(teams, 0.0), 3.0, 13.5, 2.0, n_sims=200)
    assert odds.division["AE0"] == 1.0
    assert odds.bye["AE0"] == 1.0
    assert odds.mean_wins["AE0"] == len(afc)


def test_simulation_breaks_ties_head_to_head():
    teams = league()
    # AE1 and AE2 finish 1-1 with the best records in the division; AE2 won
    # their game, so it wins the division every time.
    played = [
        game(0, "AE2", "AE1", week=1, margin=3), game(1, "NE0", "AE2", week=2, margin=3),
        game(2, "AE1", "NE1", week=2, margin=3), game(3, "NE2", "AE0", week=2, margin=3),
        game(4, "NE3", "AE3", week=2, margin=3),
    ]
    odds = simulate(teams, played, [], dict.fromkeys(teams, 0.0), 3.0, 13.5, 2.0, n_sims=200)
    assert odds.division["AE2"] == 1.0


def test_simulation_keeps_played_playoff_results():
    teams = league()
    strength = dict.fromkeys(teams, 0.0) | {"AE0": 300.0}
    afc = [t for t in sorted(teams) if teams[t].conference == "AFC" and t != "AE0"]
    played = [game(i, "AE0", t, week=i + 1, margin=10) for i, t in enumerate(afc)]
    title = simulate(teams, played, [], strength, 3.0, 13.5, 2.0, n_sims=200).super_bowl["AE0"]
    assert title == 1.0
    # Every possible playoff opponent has already knocked it out.
    upsets = [replace(game(100 + i, "AE0", t, week=20, margin=-7), game_type="DIV") for i, t in enumerate(afc)]
    odds = simulate(teams, played + upsets, [], strength, 3.0, 13.5, 2.0, n_sims=200)
    assert odds.bye["AE0"] == 1.0
    assert odds.conference["AE0"] == 0.0


def playoff_game(i: int, kind: str, home: str, away: str, margin: int | None = None) -> Game:
    week = {"WC": 19, "DIV": 20, "CON": 21, "SB": 22}[kind]
    return replace(game(i, home, away, week=week, margin=margin), game_type=kind)


def tied_season() -> list[Game]:
    """Every AFC team finishes 1-1 without a head-to-head, division or
    conference edge, so simulated seeds are pure coin flips."""
    games = []
    for i, t in enumerate(sorted(t for t in league() if t.startswith("A"))):
        games += [game(2 * i, t, "N" + t[1:], week=1, margin=3), game(2 * i + 1, "N" + t[1:], t, week=2, margin=3)]
    return games


AFC_WILD_CARD = [("AN0", "AE1"), ("AS0", "AE2"), ("AW0", "AN1")]


def test_real_bracket_replaces_simulated_seeds():
    teams = league()
    wild_card = [playoff_game(100 + i, "WC", h, a) for i, (h, a) in enumerate(AFC_WILD_CARD)]
    odds = simulate(teams, tied_season(), [], dict.fromkeys(teams, 0.0), 3.0, 13.5, 2.0, n_sims=500,
                    scheduled_playoffs=wild_card)
    field = {t for pair in AFC_WILD_CARD for t in pair}
    # The three hosts and the bye team won their divisions. The bye goes to the
    # division without a host, and never to a team playing this weekend.
    assert {t for t in field if odds.playoffs[t] == 1.0} == field
    assert odds.division["AN0"] == odds.division["AS0"] == odds.division["AW0"] == 1.0
    assert odds.bye["AE0"] + odds.bye["AE3"] == pytest.approx(1)
    assert all(odds.playoffs[t] == 0.0 for t in teams if t[0] == "A" and t not in field | {"AE0", "AE3"})


def test_beaten_playoff_teams_have_no_title_odds():
    teams = league()
    zero = dict.fromkeys(teams, 0.0)
    # Every host wins; all records are equal, so only the listed games say who meets whom.
    played = tied_season() + [
        playoff_game(100 + i, "WC", h, a, margin=7) for i, (h, a) in enumerate(AFC_WILD_CARD)
    ]
    odds = simulate(teams, played, [], zero, 3.0, 13.5, 2.0, n_sims=500)
    assert all(odds.conference[a] == 0.0 for _, a in AFC_WILD_CARD)

    divisional = [playoff_game(200, "DIV", "AE0", "AS0", margin=-3), playoff_game(201, "DIV", "AN0", "AW0", margin=3)]
    odds = simulate(teams, played + divisional, [], zero, 3.0, 13.5, 2.0, n_sims=500)
    assert odds.conference["AS0"] + odds.conference["AN0"] == pytest.approx(1)

    final = playoff_game(300, "CON", "AN0", "AS0", margin=-3)
    odds = simulate(teams, played + divisional + [final], [], zero, 3.0, 13.5, 2.0, n_sims=500)
    assert odds.conference["AS0"] == 1.0


def test_games_finished_midweek_count_in_the_odds(monkeypatch):
    teams = league()
    abbrs = sorted(teams)
    pairs = list(zip(abbrs[::2], abbrs[1::2]))
    games = [game(i, h, a, week=1, margin=3) for i, (h, a) in enumerate(pairs)]
    # Week 2 is under way: its first game is over, the rest aren't.
    games += [game(50 + i, a, h, week=2, margin=3 if i == 0 else None) for i, (h, a) in enumerate(pairs)]
    model = SimpleNamespace(
        name="stub", _season=2026, hfa=SimpleNamespace(value=2.0), preseason=None,
        start_season=lambda *a: None, update_week=lambda *a: None, primary_qb=lambda t: None,
        ratings=lambda: dict.fromkeys(teams, 0.0), rating_with=lambda t, qb: 0.0, injury_cost=lambda *a: 0.0,
        breakdown=lambda t: dict.fromkeys(("offense", "defense", "special_teams", "scoring"), 0.0),
        predict=lambda g: 0.0, preseason_rating=lambda t: 0.0,
    )
    monkeypatch.setattr(report.backtest, "run", lambda *a, **k: [])
    monkeypatch.setattr(report.market, "implied_ratings", lambda *a: ({}, 0.0))
    monkeypatch.setattr(report.notes, "attach", lambda *a: {})
    data = report.build(model, games, 2026, 1, teams, {"rating_sd": [[1, 22, 3.7]], "game_sd": 13.5})
    by_team = {t["team"]: t for t in data["teams"]}
    # Every game has one winner, and the finished one has a known winner.
    assert sum(t["odds"]["projected_wins"] for t in data["teams"]) == pytest.approx(32, abs=0.5)
    assert by_team[pairs[0][1]]["odds"]["projected_wins"] == 1.0
    assert by_team[pairs[0][0]]["odds"]["projected_wins"] == 1.0
    # The record shown still covers completed weeks only.
    assert by_team[pairs[0][1]]["wins"] == 0


def test_idle_teams_in_the_playoffs_are_not_on_a_bye_week():
    teams = league()
    rank = {t: i for i, t in enumerate(sorted(teams), 1)}
    names = ["bye", "winner", "loser", "watching"]
    bye, winner, loser, watching = sorted(teams)[:4]
    regular = [game(1, bye, winner, week=18, margin=3), game(2, loser, watching, week=18, margin=3)]
    wild_card = replace(game(3, winner, loser, week=19, margin=3), game_type="WC")
    divisional = replace(game(4, bye, winner, week=20, margin=3), game_type="DIV")

    def idle(played, through):
        chance = {watching: 0.0}
        return {
            name: report.team_context(t, played, [], rank, teams, None, through, chance.get(t, 1.0)).get("idle")
            for name, t in zip(names, (bye, winner, loser, watching))
        }

    assert idle(regular[:1], 18)["loser"] == "bye week"
    assert idle(regular + [wild_card], 19) == {
        "bye": "first-round bye", "winner": None, "loser": None, "watching": "missed the playoffs"}
    assert idle(regular + [wild_card, divisional], 20) == {
        "bye": None, "winner": None, "loser": "out of the playoffs", "watching": "missed the playoffs"}
