# EPLcast

Premier League, Serie A, La Liga, Bundesliga and Ligue 1 match prediction and season projection.

**[Premier League](https://hle0110.github.io/EPLcast/)**, **[Serie A](https://hle0110.github.io/EPLcast/serie-a/)**, **[La Liga](https://hle0110.github.io/EPLcast/laliga/)**, **[Bundesliga](https://hle0110.github.io/EPLcast/bundesliga/)** and **[Ligue 1](https://hle0110.github.io/EPLcast/ligue-1/)**, updated automatically twice a week.

## What it does

Points already won are taken from real results, and every remaining fixture is simulated 5,000 times in its published order to project how the season finishes, with title, top four and relegation probabilities. Once a season ends the projection rolls forward to the next one.

Each league's site has five sections:

- **Table**: live table, projected finish, title, top four and relegation chances, the live track record against bookmakers, the title, top four and relegation races over the season, and the probability of every club finishing in every position.
- **Matches**: home, draw and away probabilities for the next round, and how each result would change the season for both clubs.
- **Clubs**: a page per club with its finishing position chances, likely points range, what it needs to stay up, finish top four or win the title, Elo history, recent results and every remaining fixture.
- **Accuracy**: season by season results against held-out matches, a comparison with bookmakers' closing odds, a calibration check, and a live record of predictions saved before kick-off.
- **Method**: how the model and simulation work, and what they cannot see.

The same numbers are published as JSON at `api/projection.json`, `api/fixtures.json` and `api/accuracy.json`, with the same three files under `serie-a/api/`, `laliga/api/`, `bundesliga/api/` and `ligue-1/api/`.

The Premier League model is trained on every match since the 2021/22 season in the top four English divisions, using Elo ratings, rolling 9 match form, shots on target, last season's division and whether a club is in its first top-flight season after promotion. Draw probabilities are then scaled by a factor fitted only on earlier seasons. Seasons from 2017/18 to 2020/21 are loaded too, but only to warm up the ratings and form, never as training rows, so no club starts the training period on a blank rating.

## Leagues

The Serie A, La Liga, Bundesliga and Ligue 1 models are trained on matches from all five leagues, with two extra inputs: the goals each side would be expected to score from running attack and defence ratings. Measured on 5,852 held-out matches across the five leagues from 2023/24, this lowered log loss in every one of the four, and no full season in any of them got worse by more than 0.005. Pick accuracy did not rise everywhere: it fell slightly in La Liga and the Bundesliga. It made one Premier League season clearly worse, so the Premier League keeps its own model. `experiments/multi_league.py` reproduces the comparison.

Each league has its own data, model fit, prediction log and pages. The Premier League keeps the root paths; the others use `data/<league>/`, `predictions/<league>/` and `docs/<league>/`, where `<league>` is `serie-a`, `laliga`, `bundesliga` or `ligue-1`. Settings live in `leagues.py`. Set `EPLCAST_LEAGUE` to run the same commands for another league:

```bash
EPLCAST_LEAGUE=serie-a python update_data.py
EPLCAST_LEAGUE=serie-a python main.py
```

Serie A is ranked by points, then head-to-head points and goal difference, goal difference and goals scored, with a play-off for first place or between 17th and 18th ([FIGC notice 244/A, 2026-27](https://files.figc.it/version/c:ZmUzYzk0MzUtMzU0Zi00:YTk3YzZiZGEtYmExYi00/244%20-%20Deroga%20art.%2051%20NOIF%20-%20Determinazione%20classifica%20Campionato%20Serie%20A%20ss%202026%20-%202027.pdf)). Play-offs are estimated from the match model, and the exception for clubs in a European final is not modelled. Points deductions are not modelled. The model settings were tuned on English data.

La Liga follows [article 29 of the Spanish federation's competition rules](https://rfef.es/sites/default/files/2025-11/20251112_Reglamento_de_Competiciones_2025.pdf): clubs level on points are separated by their meetings, then overall goal difference and goals scored, starting again for any clubs still level. Fair play points and the final play-off are replaced by lots.

The Bundesliga follows [section 2 of the DFL match rules](https://media.bundesliga-gruppe.de/sites/2/2026/08/Spielordnung-SpOL-2026-08-04-Stand.pdf): goal difference, goals scored, the aggregate of the meetings between level clubs, away goals in them and all away goals, with lots in place of the final play-off. Two clubs go down directly and the third from bottom plays a two-leg tie against a second-division club. The two chances are shown separately and the tie is not predicted.

Ligue 1 follows [article 518 ter of the LFP competition rules for 2026/27](https://www.lfp.fr/assets/26_27_LFP_STATUTS_REGLEMENTS_08_09_2026_f2aaaaa325.pdf): goal difference, then points and goal difference in the meetings between level clubs, goals scored, wins and away wins, with lots in place of the disciplinary record. Relegation works as in the Bundesliga. Its fixture feed has listed one return match with the clubs the wrong way round; where a pairing appears twice and its reverse never, the later one is reversed and the run logs a warning.

If an update for a league other than the Premier League fails, the other leagues still publish, the failed one keeps its last good build and the run is marked failed.

## Accuracy

Current accuracy and log loss, with bookmakers' closing odds and an always-home-win baseline for comparison, are on each league's Accuracy page: [Premier League](https://hle0110.github.io/EPLcast/accuracy.html), [Serie A](https://hle0110.github.io/EPLcast/serie-a/accuracy.html), [La Liga](https://hle0110.github.io/EPLcast/laliga/accuracy.html), [Bundesliga](https://hle0110.github.io/EPLcast/bundesliga/accuracy.html) and [Ligue 1](https://hle0110.github.io/EPLcast/ligue-1/accuracy.html). They are recalculated on every run over that league's matches from 2023/24 onward, each season predicted by a model trained only on games played before it started, so they move as the season goes on. Published football models rarely clear the mid 50s on three way outcome prediction, since a team can dominate a match and still lose to a deflection.

Premier League season projections are checked separately by replaying 2023/24 to 2025/26 from three points in each season; this has not been done for the other leagues. In England, clubs in their first Premier League season had been overrated all season long, by about 0.16 points a game, so the model now learns that effect directly.

## Staying current

A GitHub Actions workflow is scheduled every Tuesday and Friday on GitHub's servers, and often starts hours late. Tuesday picks up the weekend round, Friday picks up midweek fixtures. For each league it downloads the latest results and closing odds from football data co uk and the fixture list from fixturedownload.com, retrains, rebuilds the projection and publishes the updated site. Predictions are saved for the next round and every other match in the following eight days. No local machine involved.

## Running locally

```bash
pip install -r requirements.txt
python update_data.py
python main.py
```

Needs pandas, numpy and scikit learn. These commands run the Premier League. A full run takes under a minute and writes the site to `docs/`, plus these files in `predictions/`:

| File | Contents |
|---|---|
| `epl_season_projection.csv` (`season_projection.csv` for other leagues) | Projected points and probabilities for every club |
| `position_probabilities.csv` | Chance of each club finishing in each position |
| `probability_history.csv` | Probabilities recorded whenever they move, for the race charts |
| `match_predictions.csv` | Every match prediction, saved before kick-off |

`data/matches.csv` holds results, shots, cards, corners, closing odds and, from 2026/27, expected goals. `data/fixtures.csv` holds the current fixture list. `python update_data.py --rebuild` downloads everything from scratch.

Tests run with `python -m pytest tests`, covering data integrity, projection maths, feature leakage, the fetch exit codes, and a check that the simulator builds exactly the same features the model was trained on. The scheduled workflow runs them too.

## Limitations

Promotion and relegation are not modelled for future seasons, so anything beyond the current one uses each league's current clubs. Injuries, transfers and fixture congestion are not represented. If the fixture list cannot be fetched, the last saved copy is used, and without one the remaining fixtures are simulated in a random order and the Matches page stays empty.

Season rollover is not automated. Promotion and relegation for 2027-28 require a manual check of club names: when the promoted clubs are known, make sure the fixture source's spellings map to the names in the results data (`aliases`, and for La Liga `names`, in `leagues.py`). In England, if a spelling does not map, the scheduled run fails its data health check once the new season's clubs can be inferred from the results data, usually after the Championship's opening weekend and before the Premier League starts, and keeps failing until the alias is added. Outside England only two divisions are loaded, so the new clubs may not be inferred until they have played.

Data from [football-data.co.uk](https://www.football-data.co.uk/) and [fixturedownload.com](https://fixturedownload.com/). Predictions are statistical estimates, not betting advice.

## License

MIT, see [LICENSE](LICENSE). This covers the code, not the match data.
