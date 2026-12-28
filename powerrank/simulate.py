"""Monte Carlo of the rest of the season: playoff, division, bye and title odds.

Each simulation draws every team's true strength once from its rating's
uncertainty (so a team that is secretly better stays better all season), then
plays each remaining game with the usual game-to-game noise. Standings use
simplified NFL tiebreakers: win percentage, then head-to-head among the tied
teams, then division record (for division races) or conference record, then
a coin flip. The real rules go on to common games and strength of victory,
which rarely decide anything the simplified order doesn't.

Playoffs: 7 seeds per conference, 4 division winners first, only the 1 seed
gets a bye, the higher seed hosts, the Super Bowl is neutral. Once the
schedule lists a playoff round, its real matchups replace the simulated ones,
and playoff games already played use their real results.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from powerrank.data import Game
from powerrank.teams import Team

N_SIMS = 10_000


@dataclass
class SeasonOdds:
    mean_wins: dict[str, float]
    playoffs: dict[str, float]
    division: dict[str, float]
    bye: dict[str, float]
    conference: dict[str, float]
    super_bowl: dict[str, float]


def simulate(
    teams: dict[str, Team],
    played: list[Game],
    remaining: list[tuple[Game, float]],
    strength: dict[str, float],
    rating_sd: float,
    game_sd: float,
    hfa: float,
    n_sims: int = N_SIMS,
    seed: int = 0,
    scheduled_playoffs: Sequence[Game] = (),
) -> SeasonOdds:
    """`remaining` pairs each unplayed regular-season game with the expected
    home margin; `strength` is each team's rating for playoff games.
    `scheduled_playoffs` are playoff games on the schedule but not yet played."""
    rng = np.random.default_rng(seed)
    abbrs = sorted(teams)
    idx = {t: i for i, t in enumerate(abbrs)}
    n = len(abbrs)
    conf = np.array([teams[t].conference for t in abbrs])
    div = np.array([teams[t].division for t in abbrs])
    delta = rng.normal(0.0, rating_sd, (n_sims, n))

    # Results: wins (ties count half) overall, in division and in conference,
    # and head-to-head wins between every pair. The last axis is simulations.
    wins, games_played = np.zeros((n, n_sims)), np.zeros(n)
    div_wins, div_games = np.zeros((n, n_sims)), np.zeros(n)
    conf_wins, conf_games = np.zeros((n, n_sims)), np.zeros(n)
    h2h = np.zeros((n, n, n_sims))

    def add(h: int, a: int, home_result: np.ndarray | float) -> None:
        tallies = [(wins, games_played)]
        if div[h] == div[a]:
            tallies.append((div_wins, div_games))
        if conf[h] == conf[a]:
            tallies.append((conf_wins, conf_games))
        for won, games in tallies:
            won[h] += home_result
            won[a] += 1.0 - home_result
            games[[h, a]] += 1
        h2h[h, a] += home_result
        h2h[a, h] += 1.0 - home_result

    for g in played:
        if g.game_type == "REG":
            add(idx[g.home], idx[g.away], 1.0 if g.home_margin > 0 else 0.0 if g.home_margin < 0 else 0.5)
    for g, mean in remaining:
        h, a = idx[g.home], idx[g.away]
        margin = mean + delta[:, h] - delta[:, a] + rng.normal(0.0, game_sd, n_sims)
        add(h, a, (margin > 0).astype(float))

    def pct(won: np.ndarray, games: np.ndarray) -> np.ndarray:
        return (won / np.maximum(games, 1)[:, None]).T

    win_pct, div_pct, conf_pct = pct(wins, games_played), pct(div_wins, div_games), pct(conf_wins, conf_games)
    coin = rng.random((n_sims, n))
    # Playoff games already played: decided[i, j] is the winner, or -1.
    decided = np.full((n, n), -1)
    for g in played:
        if g.game_type != "REG":
            h, a = idx[g.home], idx[g.away]
            decided[h, a] = decided[a, h] = h if g.home_margin > 0 else a
    bracket = [g for g in played if g.game_type != "REG"] + list(scheduled_playoffs)
    playoffs = _Playoffs(np.array([strength[t] for t in abbrs]) + delta, hfa, decided)

    counts = {k: np.zeros(n) for k in ("playoffs", "division", "bye", "conference", "super_bowl")}

    def count(what: str, who: np.ndarray) -> None:
        counts[what] += np.bincount(who.ravel(), minlength=n)

    # Each season's playoff games in order: 6 per conference, then the Super Bowl.
    noise = rng.normal(0.0, game_sd, (n_sims, 13))
    champions = []
    for c, conference in enumerate(sorted(set(conf))):
        members = np.flatnonzero(conf == conference)
        listed = {
            kind: [(idx[g.home], idx[g.away], g.neutral) for g in bracket if g.game_type == kind and idx[g.home] in members]
            for kind in ("WC", "DIV", "CON")
        }
        seeds = _real_seeds(listed["WC"], members, div, win_pct, div_pct, conf_pct, h2h, coin)
        if seeds is None:
            seeds = _seed_conference(members, div, win_pct, div_pct, conf_pct, h2h, coin)
        count("playoffs", seeds)
        count("division", seeds[:, :4])
        count("bye", seeds[:, 0])
        champions.append(playoffs.conference(seeds, noise[:, 6 * c : 6 * c + 6], listed["DIV"], listed["CON"]))
        count("conference", champions[-1])
    count("super_bowl", playoffs.play(*champions, noise[:, 12], neutral=True))

    as_dict = lambda arr: {t: float(arr[idx[t]]) for t in abbrs}
    return SeasonOdds(
        mean_wins=as_dict(wins.mean(axis=1)),
        **{k: as_dict(v / n_sims) for k, v in counts.items()},
    )


def _rank(members: np.ndarray, pct, secondary, h2h, coin) -> np.ndarray:
    """Order teams in every simulation: win pct, head-to-head among teams tied
    on win pct, then `secondary` (division or conference record), then a coin
    flip. `members` has one row of team indices per simulation."""
    take = lambda values: np.take_along_axis(values, members, axis=1)
    own_pct = take(pct)
    size = members.shape[1]
    won, met = np.zeros(members.shape), np.zeros(members.shape)
    sims = np.arange(len(members))
    for i in range(size):
        for j in range(i + 1, size):
            tied = np.flatnonzero(np.abs(own_pct[:, i] - own_pct[:, j]) < 1e-6)
            if not len(tied):
                continue
            a, b, s = members[tied, i], members[tied, j], sims[tied]
            a_won, b_won = h2h[a, b, s], h2h[b, a, s]
            won[tied, i] += a_won
            won[tied, j] += b_won
            met[tied, i] += a_won + b_won
            met[tied, j] += a_won + b_won
    h2h_pct = np.divide(won, met, out=np.full(members.shape, 0.5), where=met > 0)
    # lexsort sorts ascending with the last key first in importance.
    order = np.lexsort((-take(coin), -take(secondary), -h2h_pct, -own_pct), axis=1)
    return np.take_along_axis(members, order, axis=1)


def _seed_conference(members, div, pct, div_pct, conf_pct, h2h, coin) -> np.ndarray:
    """Seeds 1-7 per simulation: division winners, then three wild cards."""
    ranked = [
        _rank(np.tile(members[div[members] == d], (len(pct), 1)), pct, div_pct, h2h, coin)
        for d in sorted(set(div[members]))
    ]
    winners = np.column_stack([r[:, 0] for r in ranked])
    others = np.column_stack([r[:, 1:] for r in ranked])
    return np.column_stack(
        [_rank(winners, pct, conf_pct, h2h, coin), _rank(others, pct, conf_pct, h2h, coin)[:, :3]]
    )


def _real_seeds(wild_card, members, div, pct, div_pct, conf_pct, h2h, coin) -> np.ndarray | None:
    """Seeds 1-7 per simulation from the real wild card games, or None until
    all three are listed. They settle who is in, who hosts and who has the
    bye. Seeds 2-4 (visited by 7-5) are ordered by record; a tie there can
    still differ between simulations, until the next round is listed."""
    hosts = [home for home, _, _ in wild_card]
    visitors = [away for _, away, _ in wild_card]
    open_division = set(div[members]) - set(div[hosts])
    if len(wild_card) != 3 or len(open_division) != 1:
        return None
    n = len(pct)
    # The bye team won the one division without a host.
    candidates = np.array([t for t in members if div[t] in open_division and t not in visitors])
    bye = _rank(np.tile(candidates, (n, 1)), pct, div_pct, h2h, coin)[:, 0]
    ranked = _rank(np.tile(hosts, (n, 1)), pct, conf_pct, h2h, coin)
    place = np.column_stack([(ranked == h).argmax(axis=1) for h in hosts])
    # Better host first; between equal hosts, the one visited by the worse team.
    order = np.lexsort((place, pct[:, visitors].round(9), -pct[:, hosts].round(9)), axis=1)
    return np.column_stack([bye, np.array(hosts)[order], np.array(visitors)[order[:, ::-1]]])


class _Playoffs:
    """Plays one game per simulation at a time; every argument is an array
    with one entry per simulation."""

    def __init__(self, strength: np.ndarray, hfa: float, decided: np.ndarray):
        self.strength, self.hfa, self.decided = strength, hfa, decided
        self.sims = np.arange(len(strength))

    def play(self, home, away, noise, neutral: bool = False) -> np.ndarray:
        margin = self.strength[self.sims, home] - self.strength[self.sims, away] + (0.0 if neutral else self.hfa) + noise
        known = self.decided[home, away]
        return np.where(known >= 0, known, np.where(margin > 0, home, away))

    def conference(self, seeds: np.ndarray, noise: np.ndarray, divisional=(), championship=()) -> np.ndarray:
        """The conference champion. Teams are tracked by seed, since the best
        remaining seed always hosts the worst. `divisional` and `championship`
        are the real (home, away, neutral) games, once the schedule has them."""

        def game(high, low, draw):
            home, away = seeds[self.sims, high], seeds[self.sims, low]
            return np.where(self.play(home, away, noise[:, draw]) == home, high, low)

        def real(matchup, draw):
            home, away, neutral = matchup
            full = lambda team: np.full(len(seeds), team)
            return self.play(full(home), full(away), noise[:, draw], neutral)

        if len(championship) == 1:
            return real(championship[0], 5)
        if len(divisional) == 2:
            winners = np.column_stack([real(m, 3 + i) for i, m in enumerate(divisional)])
            last_two = np.sort((seeds[:, None, :] == winners[:, :, None]).argmax(axis=2), axis=1)
        else:
            seed = lambda k: np.full(len(seeds), k)
            alive = np.sort(np.column_stack(
                [seed(0)] + [game(seed(hi), seed(lo), draw) for draw, (hi, lo) in enumerate(((1, 6), (2, 5), (3, 4)))]
            ), axis=1)
            last_two = np.sort(
                np.column_stack([game(alive[:, 0], alive[:, 3], 3), game(alive[:, 1], alive[:, 2], 4)]), axis=1
            )
        return seeds[self.sims, game(last_two[:, 0], last_two[:, 1], 5)]
