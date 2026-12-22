# power-rankings

NFL power rankings built to predict, not to reward records. Each team's rating
is the number of points it would beat a league-average team by on a neutral
field. See [PLAN.md](PLAN.md) for the full design.

## Setup

```sh
pip install -r requirements.txt
```

Data comes from [nflverse](https://github.com/nflverse) and is cached in
`data/cache/` for six hours. Pass `--refresh` to re-download.

## Usage

```sh
python -m powerrank rank                 # current ratings + next week's lines, writes site/rankings.json
python -m powerrank rank --model ridge   # same, using a baseline
python -m powerrank backtest             # score every model week by week vs. the closing line
python -m powerrank fit                  # refit the epa model's weights (once per offseason)
python -m pytest                         # tests
```

`rank` only counts fully completed weeks, so running it mid-week never mixes
in Thursday's game.

## Website

`site/` is a static page (plain HTML, CSS and JavaScript, no build step) that
reads `site/rankings.json`. It has a sortable ranking table, an S-F tier list
and a games view comparing the model's lines with Vegas; clicking a team opens
its breakdown, résumé and playoff odds. Preview locally:

```sh
python -m http.server -d site     # then open http://localhost:8000
```

Live at https://devz0r.github.io/power-rankings/. `.github/workflows/pages.yml`
deploys `site/` to GitHub Pages whenever it changes and after each weekly run
(needs Settings -> Pages -> Source: GitHub Actions).

## Projected starters

The schedule's projected starting QB can lag behind the news (a QB placed on
injured reserve can stay listed). `rank` checks each upcoming starter against
nflverse's weekly rosters; if he isn't active, it projects the active QB with
the most starts for that team this season, and a main QB on injured reserve
no longer counts toward the "healthy" rating.

Team cards show the starter's rating from the
[QB rankings site](https://devz0r.github.io/QBrankings/), read live in the
browser. It is context only: in testing, using CQR in the model predicted
games no better than the QB rating it already has.

## Track record and checks

`site/history.json` keeps every prediction as last published before kickoff
(`powerrank/track.py`), then adds the final score and closing lines. The Track
record tab grades it. Published predictions start in week 7 of 2026.

`rank` flags a game (`starter_warning`) when a QB adjustment pulls the line 3+
points from Vegas, or the two are 6+ apart: usually a wrong or late-changing
starter. The flag never changes a rating.

## Rankings output

`python -m powerrank rank` writes `site/rankings.json`. For each team:

| field | meaning |
|---|---|
| `rank`, `rating` | strength for its next game, in points vs. an average team on a neutral field, with the projected starting QB and that week's injury report |
| `range` | 80% range for the rating (about +/-4.7 points; calibrated from history) |
| `chance_best`, `chance_top5` | how likely the team is truly #1 / top 5, given that uncertainty |
| `tier` | S-F, split at the natural gaps in the ratings |
| `previous_rank`, `rank_change`, `rating_change` | versus last week |
| `healthy_rating` | with its main QB and nobody ruled out |
| `breakdown` | offense / defense / special teams / scoring / quarterback / injuries, summing to `rating` |
| `preseason_rating`, `offseason` | where it started and why (QB change, veteran QB, new coach) |
| `wins`, `losses`, `ties`, `point_diff` | the record |
| `strength_of_record` | chance a typical playoff team (average of the top 14 ratings) would have done at least as well against this schedule; lower is more impressive |
| `best_win`, `worst_loss` | judged by the opponent's current rating |
| `remaining_schedule` | average strength of opponents left, counting home and away |
| `odds` | projected wins and chances to make the playoffs, win the division, get the 1 seed, win the conference and win the Super Bowl, from 10,000 simulated seasons |
| `vegas_rating`, `vegas_difference` | the market's implied rating (from this season's point spreads, recent weeks weighted most) and how far this model is from it |

It also lists next week's games with the model's line, win probability and
the market's line.

The résumé, odds and Vegas numbers are shown beside the ranking; none of
them feed into it.

## Projected scores

A second model predicts total points (`powerrank/models/totals.py`), and each
game's projected score combines it with the margin: home = (total + margin) / 2,
away = (total - margin) / 2. It uses the league's recent scoring level,
opponent-adjusted points scored/allowed and pace (plays per game), the margin
model's per-play efficiency, both teams' QB and injury adjustments, and roof
type (actual weather is only recorded after games, so it can't be used).

| total points, mean absolute error | model | Vegas over/under |
|---|---|---|
| 2016-2025 (held out) | 10.64 | 10.44 |
| 2026 through week 12 | 10.95 | 10.43 |

Picking the model's side of the over/under went 1361-1377 on 2016-2025 and
77-101 in 2026: no betting edge. Knowing who plays QB was the biggest single
help, as it was for the margin.

## Team notes

Each team gets a one-to-two sentence note on why it moved. The code works out
the facts (what moved the rating, last game, streak, QB and injury situation,
odds, Vegas gap); `claude-sonnet-5-5` turns them into prose, seeing all 32
teams in one request so the notes don't repeat each other. Every number in a
note has to appear in that team's facts, and any note that fails the check,
or any API trouble, falls back to a plain template (`note_source` in the JSON
says which). A note is reused until its facts change, so a rerun with nothing
new costs nothing and doesn't change the page.

Set the repo secret `ANTHROPIC_API_KEY` (Settings -> Secrets and variables ->
Actions) to turn on Claude-written notes; without it every note is a
template. Locally, export the same variable, or run
`python -m powerrank rank --no-ai`. `POWERRANK_NOTES_MODEL` overrides the model.

## Weekly update

`.github/workflows/weekly-rankings.yml` runs every Tuesday after Monday Night
Football, with retries Tuesday evening and Wednesday in case nflverse hasn't
published the play-by-play yet. It runs again Saturday morning with the final
injury reports and latest projected starters, which can move this week's
ratings, ranks and lines but adds no games. Each run tests, regenerates
`site/rankings.json`, and commits it if anything changed. It can also be run
by hand from the Actions tab.

## Models

| model   | what it is |
|---------|------------|
| `epa`   | **Default.** Opponent-adjusted play-by-play efficiency (pass, rush, interceptions, special teams) blended with score margin, starting each season from a preseason projection, and adjusted for who starts at QB and who is ruled out. Gives each team an offense / defense / special teams / scoring / QB / injuries breakdown. |
| `ridge` | Baseline: opponent-adjusted point differential, with last season as a prior |
| `elo`   | Baseline: FiveThirtyEight-style Elo, in points |

## Results

Mean absolute error of the predicted margin, predicting each week using only
earlier results. Tuned on 2006-2015, tested on 2016-2025, which the model
never saw while being tuned.

| | 2006-2015 (tuning) | 2016-2025 (held out) |
|---|---|---|
| elo | 10.89 | 10.19 |
| ridge | 10.83 | 10.17 |
| epa | 10.77 | 10.08 |
| closing line | 10.71 | 9.78 |

What the tuning found:
- Play-by-play efficiency predicts better than score margin in weeks 5-9 but
  worse early in the season, and the blend comes out even with score margin
  overall. Its main value so far is the unit breakdown and the foundation for
  quarterback adjustments.
- Down-weighting garbage time, neutralizing fumble recoveries, separate
  shrinkage for defense and rushing, and weighting recent games more all moved
  the error by less than 0.01 points, below the noise. Recency weighting made
  it worse.
- Preseason projections (last two seasons, QB change and whether the new QB
  is a veteran, coach change, draft capital) beat simple carryover for teams
  that changed quarterback (5.26 vs 5.44 RMSE on full-season strength,
  2016-2025) and tie it overall. A new QB cuts the carryover of last
  season's passing offense by more than half; a new coach does the same for
  the run game. Prior strengths come from empirical Bayes (play-to-play noise
  divided by projection error), and cross-validation confirms they are
  right: halving or doubling them is worse. Overall game accuracy is
  unchanged: public offseason information explains only ~20% of how good a
  team turns out to be.
- **Quarterbacks are the biggest single improvement** (10.18 -> 10.10
  held out). Each QB has a career rating (EPA per play above what his
  opponents usually allow, older plays fading with a 40-week half-life,
  shrunk toward a below-average unknown). A game's adjustment is the
  starter's rating minus the mix of QBs behind the team's numbers. In the 329
  held-out games where this moved the line 2+ points, error fell from 10.54
  to 10.06 and the model's lines got much closer to the market's.
- Non-QB injuries (recent snap share of players ruled Out/Doubtful) help a
  little: ~0.8 points per full-time starter out, 0.01 points of held-out
  error. Separate weights by position overfit the few seasons of data.
  Injury reports come out Wednesday-Friday, so the Tuesday rankings
  usually can't include the coming week's; they do include projected
  starting QBs.
- Preseason market win totals would be the biggest single improvement for
  the first month, but are left out on purpose so the model stays
  independent of Vegas.
- The remaining ~0.4 point gap to the closing line is mostly information the
  market has and this model doesn't yet: injuries, quarterback changes, and
  offseason moves (plan steps 3 and 4).
