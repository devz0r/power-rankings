"""Play-by-play, aggregated to one row per (game, offense, play kind, garbage time).

Raw nflverse play-by-play is ~50k rows x 370 columns per season. The models
only need sums, so each season is reduced once and cached. Luck adjustments
(fumble recoveries, garbage-time weight) are applied later by the model, so
the cached sums stay raw and the adjustments stay tunable.

Kinds:
  pass    dropbacks (incl. scrambles and sacks), from the offense's view
  rush    designed runs
  kick    field goals and extra points, offense = kicking team
  return  kickoffs and punts, offense = receiving team
"""

from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from powerrank.data import CACHE_DIR, CACHE_MAX_AGE_HOURS, TEAM_ALIASES

FIRST_SEASON = 1999

# Win probability outside this band counts as garbage time.
GARBAGE_WP = (0.1, 0.9)

COLUMNS = [
    "game_id", "season", "week", "posteam", "defteam", "home_team", "play_type",
    "epa", "wp", "pass", "rush", "fumble", "interception", "two_point_attempt",
    "qb_dropback", "passer_id", "rusher_id",
]

TABLES = ("team_games", "qb_games")
# nflverse sometimes revises finished seasons (e.g. its expected-points model in
# November 2026), so their copies are renewed monthly to keep every season on
# the same version.
FINISHED_MAX_AGE_DAYS = 30


def _cache_path(table: str, season: int) -> Path:
    return CACHE_DIR / f"{table}_{season}.parquet"


def _clean(plays: pl.DataFrame) -> pl.DataFrame:
    return plays.select(COLUMNS).filter(
        pl.col("epa").is_not_null() & pl.col("posteam").is_not_null() & (pl.col("two_point_attempt") != 1)
    )


def aggregate(plays: pl.DataFrame) -> pl.DataFrame:
    plays = _clean(plays)
    kind = (
        pl.when(pl.col("pass") == 1).then(pl.lit("pass"))
        .when(pl.col("rush") == 1).then(pl.lit("rush"))
        .when(pl.col("play_type").is_in(["field_goal", "extra_point"])).then(pl.lit("kick"))
        .when(pl.col("play_type").is_in(["kickoff", "punt"])).then(pl.lit("return"))
    )
    low, high = GARBAGE_WP
    fumble = pl.col("fumble") == 1
    interception = pl.col("interception") == 1
    return (
        plays.with_columns(
            kind.alias("kind"),
            ((pl.col("wp") < low) | (pl.col("wp") > high)).fill_null(False).alias("garbage"),
            pl.col("posteam").replace(TEAM_ALIASES).alias("offense"),
            pl.col("defteam").replace(TEAM_ALIASES).alias("defense"),
            (pl.col("posteam") == pl.col("home_team")).alias("offense_home"),
        )
        .filter(pl.col("kind").is_not_null())
        .group_by(["game_id", "season", "week", "offense", "defense", "offense_home", "kind", "garbage"])
        .agg(
            pl.len().alias("plays"),
            pl.col("epa").sum().alias("epa"),
            fumble.sum().alias("fumbles"),
            pl.col("epa").filter(fumble).sum().alias("fumble_epa"),
            interception.sum().alias("interceptions"),
            pl.col("epa").filter(interception).sum().alias("interception_epa"),
        )
        .sort(["game_id", "offense", "kind", "garbage"])
    )


def aggregate_qbs(plays: pl.DataFrame) -> pl.DataFrame:
    """One row per (game, team, QB): his dropbacks plus his designed runs.

    A "QB" here is anyone who dropped back for the team in that game, so a
    receiver's trick-play pass counts too; such players have too few plays to
    matter once ratings are shrunk.
    """
    plays = _clean(plays).with_columns(
        pl.col("posteam").replace(TEAM_ALIASES).alias("team"),
        pl.col("defteam").replace(TEAM_ALIASES).alias("defense"),
    )
    dropbacks = plays.filter((pl.col("qb_dropback") == 1) & pl.col("passer_id").is_not_null()).with_columns(
        pl.col("passer_id").alias("qb")
    )
    qbs = dropbacks.select("game_id", "team", "qb").unique()
    runs = (
        plays.filter((pl.col("rush") == 1) & (pl.col("qb_dropback") != 1))
        .join(qbs, left_on=["game_id", "team", "rusher_id"], right_on=["game_id", "team", "qb"])
        .with_columns(pl.col("rusher_id").alias("qb"))
    )
    fumble = pl.col("fumble") == 1
    return (
        pl.concat([dropbacks.select(runs.columns), runs])
        .group_by(["game_id", "season", "week", "team", "defense", "qb"])
        .agg(
            pl.len().alias("plays"),
            pl.col("epa").sum().alias("epa"),
            fumble.sum().alias("fumbles"),
            pl.col("epa").filter(fumble).sum().alias("fumble_epa"),
        )
        .sort(["game_id", "team", "qb"])
    )


def load_season(season: int, refresh: bool = False) -> dict[str, pl.DataFrame]:
    """Both tables for one season, from the cache if it is fresh enough."""
    paths = {t: _cache_path(t, season) for t in TABLES}
    cached = all(path.exists() for path in paths.values())
    finished = season < time.localtime().tm_year - 1
    max_age = FINISHED_MAX_AGE_DAYS * 86400 if finished else CACHE_MAX_AGE_HOURS * 3600
    stale = not cached or any(time.time() - path.stat().st_mtime > max_age for path in paths.values())
    if not stale and not refresh:
        return {t: pl.read_parquet(path) for t, path in paths.items()}

    import nflreadpy

    try:
        plays = nflreadpy.load_pbp([season])
    except Exception as exc:
        # A failed monthly renewal shouldn't stop the rankings: the old copy of
        # a finished season still works, and the next run tries again.
        if not (cached and finished):
            raise
        print(f"keeping the saved {season} play-by-play ({type(exc).__name__})")
        return {t: pl.read_parquet(path) for t, path in paths.items()}
    tables = {"team_games": aggregate(plays), "qb_games": aggregate_qbs(plays)}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for t, df in tables.items():
        df.write_parquet(paths[t])
    return tables


def load_tables(seasons: range, refresh: bool = False) -> dict[str, pl.DataFrame]:
    """Both tables across `seasons`. `refresh` re-downloads only the latest
    season; finished ones renew monthly."""
    loaded = [load_season(s, refresh=refresh and s == seasons.stop - 1) for s in seasons]
    return {t: pl.concat([season[t] for season in loaded]) for t in TABLES}
