# EPLcast

Match predictions and season projections for five football leagues, the Champions League and the Europa League, updated automatically twice a week.

| League | Table | Accuracy |
|---|---|---|
| Premier League | [view](https://hle0110.github.io/EPLcast/) | [view](https://hle0110.github.io/EPLcast/accuracy.html) |
| Serie A | [view](https://hle0110.github.io/EPLcast/serie-a/) | [view](https://hle0110.github.io/EPLcast/serie-a/accuracy.html) |
| La Liga | [view](https://hle0110.github.io/EPLcast/laliga/) | [view](https://hle0110.github.io/EPLcast/laliga/accuracy.html) |
| Bundesliga | [view](https://hle0110.github.io/EPLcast/bundesliga/) | [view](https://hle0110.github.io/EPLcast/bundesliga/accuracy.html) |
| Ligue 1 | [view](https://hle0110.github.io/EPLcast/ligue-1/) | [view](https://hle0110.github.io/EPLcast/ligue-1/accuracy.html) |
| Champions League | [view](https://hle0110.github.io/EPLcast/champions-league/) | [method](https://hle0110.github.io/EPLcast/champions-league/methodology.html) |
| Europa League | [view](https://hle0110.github.io/EPLcast/europa-league/) | [method](https://hle0110.github.io/EPLcast/europa-league/methodology.html) |

## What you get

- **Table:** projected finish, title, top four and relegation chances, and a live record against bookmakers.
- **Matches:** probabilities for the next round, shown beside the bookmakers' pre-match odds, with expected goals, the likeliest score and what each result would mean.
- **[Live](https://hle0110.github.io/EPLcast/live.html):** scores, live predictions and live odds for all seven competitions while matches are on.
- **Clubs:** finishing position chances, what each club needs, results and remaining fixtures.
- **JSON:** `api/projection.json`, `api/fixtures.json` and `api/accuracy.json` under each league.

## How it works

Points already won are banked and every remaining fixture is simulated 5,000 times. Each league applies its own tie-break rules. In the Bundesliga and Ligue 1, direct relegation and the play-off place are shown separately.

The match model averages three models (logistic regression, ordered regression and a goals model) that use Elo ratings, expected goals, recent form, shots on target and promotion status, with draw probabilities calibrated on earlier seasons. The Premier League has its own model. The other four are trained on all five leagues together.

For the Champions League and Europa League, every club in Europe is rated from its domestic results (21 leagues) and European matches, with a level per league learned from European games. The rest of the league phase and the full knockout bracket are simulated 5,000 times. No free source of UEFA odds exists, so there is no bookmaker comparison there. Their Matches pages keep a live record of how the saved predictions did.

Football is hard to predict: the model picks the right result a little over half the time, and bookmakers do somewhat better. Current figures are on the Accuracy pages, measured only on matches the model had not seen.

## Run it

```bash
pip install -r requirements.txt
python update_data.py
python main.py
python -m pytest tests -q
```

This runs the Premier League. For another, set `EPLCAST_LEAGUE` to `serie-a`, `laliga`, `bundesliga` or `ligue-1`. For the UEFA competitions run `python uefa_data.py` then `python uefa_main.py`. Pages are written to `docs/`, predictions to `predictions/`, and every match prediction is saved before kick-off. League settings are in `leagues.py`; model comparisons are in `experiments/`.

A GitHub Actions workflow runs `python update_all.py`, which updates every competition, each Tuesday and Friday, often starting hours late. If one fails, it keeps its last good build, the others still update, and an issue is opened that closes itself once the problem is gone. The [status page](https://hle0110.github.io/EPLcast/status.html) shows when each competition last updated. New seasons start by themselves. [MAINTAINING.md](MAINTAINING.md) covers what could still need a person.

## Limitations

- Injuries, transfers, line-ups, fixture congestion and points deductions are not modelled.
- Tie-break steps based on discipline or a neutral play-off are replaced by lots. Relegation play-off results are not predicted.
- Everything depends on two free data sources. If one closes or changes format, the affected pages stop updating.

## Sources and licence

Results, odds and current expected goals from [football-data.co.uk](https://www.football-data.co.uk/), past expected goals from the [XG Mind dataset](https://github.com/ddzyx/xgmind-football-xg-dataset) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); club names changed, figures rounded), fixtures and UEFA results from [fixturedownload.com](https://fixturedownload.com/). Tie rules: [Serie A](https://files.figc.it/version/c:ZmUzYzk0MzUtMzU0Zi00:YTk3YzZiZGEtYmExYi00/244%20-%20Deroga%20art.%2051%20NOIF%20-%20Determinazione%20classifica%20Campionato%20Serie%20A%20ss%202026%20-%202027.pdf), [La Liga](https://rfef.es/sites/default/files/2025-11/20251112_Reglamento_de_Competiciones_2025.pdf), [Bundesliga](https://media.bundesliga-gruppe.de/sites/2/2026/08/Spielordnung-SpOL-2026-08-04-Stand.pdf), [Ligue 1](https://www.lfp.fr/assets/26_27_LFP_STATUTS_REGLEMENTS_08_09_2026_f2aaaaa325.pdf).

Predictions are statistical estimates, not betting advice. Code is [MIT licensed](LICENSE); the licence does not cover the match data.
