import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_ideas as fi
import model_forms as mf
from features import STRENGTH_COLUMNS

STARTS = [2021, 2020, 2019, 2018]
FORMS = ['logistic', 'logistic+ordinal+poisson']
WORKERS = 6


def run(job):
    start, own, forms = job
    window = lambda df: df[df['season'] >= start]
    fi.training_rows = window
    mf.training_rows = window
    if own:
        fi.BASE = [c for c in fi.BASE if c not in STRENGTH_COLUMNS]
    study = mf.FormStudy()
    if own:
        study.frames = {'premier-league': study.frames['premier-league']}
        study.pool = study.frames['premier-league']
    return [(own, start, form, study.evaluate(form)) for form in forms]


def compare(result, reference, rng):
    difference = result['loss'].values - reference['loss'].values
    means = np.array([difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(3000)])
    full = result['season'] < 2026
    seasons = (result[full].groupby(['league', 'season'])['loss'].mean() - reference[full].groupby(['league', 'season'])['loss'].mean())
    return difference.mean(), np.percentile(means, [2.5, 97.5]), seasons


def main():
    jobs = [(start, own, FORMS) for own in (False, True) for start in STARTS]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [row for batch in pool.map(run, jobs) for row in batch]
    results = {(own, start, form): r for own, start, form, r in rows}
    rng = np.random.default_rng(5)
    for own in (False, True):
        reference = results[(own, STARTS[0], 'logistic')]
        print(f"{'Premier League own model' if own else 'Pooled model, five leagues'}: {len(reference):,} matches, log loss {reference['loss'].mean():.4f}, "
              f"accuracy {reference['hit'].mean() * 100:.2f}%")
        for form in FORMS:
            for start in STARTS:
                r = results[(own, start, form)]
                change, interval, seasons = compare(r, reference, rng)
                leagues = (r.groupby('league')['loss'].mean() - reference.groupby('league')['loss'].mean())
                print(f"  {start} {form:26s} {change:+.4f} [{interval[0]:+.4f}, {interval[1]:+.4f}] worst {seasons.max():+.4f} "
                      f"{seasons.idxmax()} acc {r['hit'].mean() * 100:.2f}%  " + ' '.join(f'{k[:4]} {v:+.4f}' for k, v in leagues.items()))


if __name__ == '__main__':
    main()
