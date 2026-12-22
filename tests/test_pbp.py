import os
import time
from types import SimpleNamespace

import polars as pl
import pytest

from powerrank import pbp


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(pbp, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(pbp, "aggregate", lambda plays: plays)
    monkeypatch.setattr(pbp, "aggregate_qbs", lambda plays: plays)

    def saved(season, days):
        for table in pbp.TABLES:
            path = tmp_path / f"{table}_{season}.parquet"
            pl.DataFrame({"copy": ["old"]}).write_parquet(path)
            os.utime(path, (time.time() - days * 86400,) * 2)
    return saved


def source(monkeypatch, fail=False):
    def load_pbp(seasons):
        if fail:
            raise ValueError("truncated download")
        return pl.DataFrame({"copy": ["new"]})
    monkeypatch.setitem(__import__("sys").modules, "nflreadpy", SimpleNamespace(load_pbp=load_pbp))


def test_finished_seasons_renew_monthly(cache, monkeypatch):
    source(monkeypatch)
    cache(2010, days=5)
    assert pbp.load_season(2010)["team_games"]["copy"][0] == "old"
    cache(2010, days=40)
    assert pbp.load_season(2010)["team_games"]["copy"][0] == "new"


def test_failed_renewal_keeps_the_saved_copy_of_a_finished_season_only(cache, monkeypatch):
    source(monkeypatch, fail=True)
    cache(2010, days=40)
    assert pbp.load_season(2010)["team_games"]["copy"][0] == "old"
    current = time.localtime().tm_year
    cache(current, days=1)
    with pytest.raises(ValueError):
        pbp.load_season(current)
