import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_ideas as fi

LEARNING = 0.035
CROSS = 0.7
BASE_GOALS = 10.0
SCALE = 3.0


def expected_margin(rating):
    return np.sign(rating) * (BASE_GOALS ** (np.abs(rating) / SCALE) - 1)


def pi_ratings(frame, learning=LEARNING, cross=CROSS):
    home_rating, away_rating = {}, {}
    out = np.zeros((len(frame), 4))
    order = frame.sort_values(['match_date', 'match_id'], kind='mergesort').index
    for i in order:
        row = frame.loc[i]
        h, a = row['home_team_name'], row['away_team_name']
        hh, ha = home_rating.get(h, 0.0), away_rating.get(h, 0.0)
        ah, aa = home_rating.get(a, 0.0), away_rating.get(a, 0.0)
        predicted = expected_margin(hh) - expected_margin(aa)
        out[frame.index.get_loc(i)] = [predicted, hh - aa, abs(predicted), hh + ha - ah - aa]
        observed = row['home_team_score'] - row['away_team_score']
        error = abs(observed - predicted)
        weight = 3.0 * np.log10(1 + error)
        home_side = weight if observed > predicted else -weight
        home_rating[h] = hh + home_side * learning
        away_rating[h] = ha + (home_rating[h] - hh) * cross
        away_rating[a] = aa - home_side * learning
        home_rating[a] = ah + (away_rating[a] - aa) * cross
    return out


def attach(study):
    for key, frame in study.frames.items():
        values = pi_ratings(frame.reset_index(drop=True))
        frame['pi_margin'] = values[:, 0]
        frame['pi_diff'] = values[:, 1]
        frame['pi_abs_margin'] = values[:, 2]
        frame['pi_overall_diff'] = values[:, 3]
    study.pool = pd.concat(study.frames.values(), ignore_index=True)
    study.cache = {}


fi.GROUPS = {'pi margin': ['pi_margin'], 'pi diff': ['pi_diff', 'pi_overall_diff'],
             'pi all': ['pi_margin', 'pi_diff', 'pi_overall_diff', 'pi_abs_margin']}


def report(study, variants):
    reference = study.evaluate(())
    rng = np.random.default_rng(5)
    print(f"reference log loss {reference['loss'].mean():.4f}, accuracy {reference['hit'].mean() * 100:.2f}% over {len(reference):,}")
    for variant in variants:
        r = study.evaluate(variant)
        difference = r['loss'].values - reference['loss'].values
        means = np.array([difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(4000)])
        seasons = (r[r['season'] < 2026].groupby(['league', 'season'])['loss'].mean()
                   - reference[reference['season'] < 2026].groupby(['league', 'season'])['loss'].mean())
        print(f"{' + '.join(variant):14s} {difference.mean():+.4f} 95% [{np.percentile(means, 2.5):+.4f}, {np.percentile(means, 97.5):+.4f}] "
              f"worst season {seasons.max():+.4f} accuracy {r['hit'].mean() * 100:.2f}%")
        print('   accuracy ' + ', '.join(f'{k} {v * 100:+.1f}' for k, v in
                                        (r.groupby('league')['hit'].mean() - reference.groupby('league')['hit'].mean()).items()))


def main():
    study = fi.Study()
    attach(study)
    report(study, [('pi margin',), ('pi diff',), ('pi all',)])


if __name__ == '__main__':
    main()
