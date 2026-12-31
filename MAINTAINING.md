# Maintaining EPLcast

EPLcast is built to run without anyone looking after it. This page says what it does by itself, and what could still need a person.

## What happens by itself

- **Every Tuesday and Friday** the workflow downloads results and fixtures, retrains, rebuilds the site and commits it.
- **End of season:** each league shows its final table. When the next fixture list is published (looked for from 1 July), it switches to the new season with the promoted clubs.
- **New club spellings:** the fixture source spells clubs differently from the results source. Known spellings are in `leagues.py`; others are matched in `club_names.py`. A name that is unclear is left alone, not guessed.
- **A competition fails:** its files go back to the last good version and the others still update.
- **No usable fixture list during a season:** the table is still projected, with the remaining games in a random order, and no matches are predicted.
- **Problems** open one GitHub issue, "Data update needs attention", which closes itself after a clean run.

## What could still need a person

| Problem | What to do |
|---|---|
| The issue names a club missing from the fixture list | Add the spelling to `aliases` for that league in `leagues.py` |
| Expected goals stop appearing in the results source | Nothing breaks: ratings switch to an estimate from shots, and the update log shows a warning |
| football-data.co.uk or fixturedownload.com closes or changes format | Change the download code in `update_data.py`, `schedule.py` or `uefa_data.py` |
| GitHub retires the `ubuntu-24.04` runner, Python 3.11 or an action version | Update `.github/workflows/weekly-update.yml` and, for Python, the versions in `requirements.txt`, then run the tests |
| A league changes its size, relegation places or tie-break rules | Edit that league in `leagues.py`; tie-breaks are in `simulate.py` |
| The Live page says live data is unavailable for days | ESPN's unofficial scoreboard changed or closed: update the address or the reading code in `live.js`. The rest of the site does not use it |
| A match never shows a score on the Live page | ESPN spells a club differently: add the spelling to `ALIASES` in `live_page.py` |
| UEFA changes the competition format | Edit `uefa_model.py` |
| The schedule is disabled after a long quiet period | Actions, Data update, Enable workflow |

## Running your own copy

1. Fork the repository and enable Actions on the fork.
2. In Settings, Pages, publish from the `docs` folder on `main`.
3. Change `BASE_URL` in `dashboard.py` to your address, and the repository links in `dashboard.py`, `site_builder.py` and `uefa_main.py`.
4. Actions, Data update, Run workflow.

To run it locally: `pip install -r requirements.txt`, then `python update_all.py`. Tests: `python -m pytest tests -q`.
