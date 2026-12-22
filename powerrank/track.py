"""The model's published record: every prediction as it stood before kickoff.

`site/history.json` keeps one row per game. A row can be rewritten by later
runs only until the game kicks off, so results never leak into a prediction.
Once a game is final its score and the closing market lines are filled in.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from powerrank.data import Game

EASTERN = ZoneInfo("America/New_York")


def kickoff(game: Game) -> datetime | None:
    if not game.gameday or not game.gametime:
        return None
    return datetime.fromisoformat(f"{game.gameday}T{game.gametime}").replace(tzinfo=EASTERN)


def update(rows: list[dict], report: dict, games: list[Game]) -> list[dict]:
    """Add the report's predictions for games that hadn't kicked off when it
    was generated, then grade every finished game."""
    schedule = {(g.season, g.week, g.home, g.away): g for g in games}
    by_key = {(r["season"], r["week"], r["home"], r["away"]): dict(r) for r in rows}
    published = datetime.fromisoformat(report["generated"])
    for m in report["games"]:
        key = (report["season"], report["next_week"], m["home"], m["away"])
        game = schedule.get(key)
        start = kickoff(game) if game else None
        if start is None or published >= start:
            continue
        by_key[key] = {
            "season": key[0], "week": key[1], "home": key[2], "away": key[3],
            "gameday": game.gameday, "published": report["generated"],
            "model_line": m["model_line"], "market_line": m["market_line"],
            "home_win_probability": m["home_win_probability"],
            "model_total": m.get("model_total"), "market_total": m.get("market_total"),
        }
    for key, row in by_key.items():
        game = schedule.get(key)
        if game is not None and game.played:
            row["home_score"], row["away_score"] = game.home_score, game.away_score
            if game.spread_line is not None:
                row["market_line"] = game.spread_line
            if game.total_line is not None:
                row["market_total"] = game.total_line
    return [by_key[k] for k in sorted(by_key)]


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text())["games"] if path.exists() else []


def save(path: Path, rows: list[dict]) -> None:
    path.write_text('{"games": [\n' + ",\n".join(json.dumps(r) for r in rows) + "\n]}\n")
