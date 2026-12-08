import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from features import (load_data, engineer_features, compute_elo, compute_rolling_form, FEATURE_COLUMNS, STRENGTH_COLUMNS)
from models import ScaledLogisticModel, adjust_draws, fit_draw_factor
from simulate import OUTCOME_ORDER
from insights import outcome_codes
from leagues import LEAGUES, league_path
from main import MODEL_C, FIRST_TRAINING_SEASON, training_rows

EVAL_SEASONS = [2023, 2024, 2025, 2026]
FIRST_HELD_OUT = FIRST_TRAINING_SEASON + 1
DRAW_INDEX = OUTCOME_ORDER.index('draw')
BASE = [c for c in FEATURE_COLUMNS if c not in STRENGTH_COLUMNS] + STRENGTH_COLUMNS
LEAGUE_WINDOW = 300
SPEEDS = {'slow': 8.0, 'fast': 48.0}
SHORT, LONG = 5, 20
GROUPS = {
    'evenness': ['abs_elo_diff', 'abs_strength_diff', 'strength_total'],
    'elo speeds': ['elo_diff_slow', 'elo_diff_fast'],
    'form windows': [f'{side}_form_{stat}_{w}' for w in ('s', 'l') for side in ('home', 'away') for stat in ('points', 'gf', 'ga')],
    'league context': ['league_home_edge', 'league_draw_rate'],
}


def add_ideas(df):
    df = df.copy()
    df['abs_elo_diff'] = df['elo_diff'].abs()
    df['abs_strength_diff'] = (df[STRENGTH_COLUMNS[0]] - df[STRENGTH_COLUMNS[1]]).abs()
    df['strength_total'] = np.exp(df[STRENGTH_COLUMNS[0]]) + np.exp(df[STRENGTH_COLUMNS[1]])
    for name, k in SPEEDS.items():
        df[f'elo_diff_{name}'] = compute_elo(df[['season', 'tier', 'match_id', 'match_date', 'home_team_name', 'away_team_name',
                                                 'home_team_score', 'away_team_score']], k=k)[0]['elo_diff'].values
    needed = ['season', 'match_date', 'home_team_name', 'away_team_name', 'home_team_score', 'away_team_score',
              'home_shots_on_target', 'away_shots_on_target']
    for tag, window in (('s', SHORT), ('l', LONG)):
        wide = compute_rolling_form(df[needed], window=window)
        for side in ('home', 'away'):
            for stat in ('points', 'gf', 'ga'):
                df[f'{side}_form_{stat}_{tag}'] = wide[f'{side}_form_{stat}'].values
    top = (df['tier'] == 1).values
    margin = (df['home_team_score'] - df['away_team_score']).where(top)
    draw = (margin == 0).astype(float).where(top)
    df['league_home_edge'] = margin.shift(1).rolling(LEAGUE_WINDOW, min_periods=50).mean().ffill().fillna(0.3).values
    df['league_draw_rate'] = draw.shift(1).rolling(LEAGUE_WINDOW, min_periods=50).mean().ffill().fillna(0.25).values
    return df


class Study:
    def __init__(self):
        self.frames = {}
        for key, league in LEAGUES.items():
            df, _ = engineer_features(load_data(os.path.join(ROOT, league_path('data', league, 'matches.csv'))))
            self.frames[key] = add_ideas(df)
        self.pool = pd.concat(self.frames.values(), ignore_index=True)
        self.cache = {}

    def season(self, key, season):
        df = self.frames[key]
        return df[(df['tier'] == 1) & (df['season'] == season)]

    def raw(self, groups, key, season):
        cache_key = (groups, key, season)
        if cache_key not in self.cache:
            columns = BASE + [c for g in groups for c in GROUPS[g]]
            test = self.season(key, season)
            cutoff = test['match_date'].min()
            train = training_rows(self.pool[self.pool['match_date'] < cutoff])
            assert train['match_date'].max() < cutoff
            model = ScaledLogisticModel(C=MODEL_C).fit(train[columns], train['result'])
            classes = list(model.classes_)
            self.cache[cache_key] = model.predict_proba(test[columns])[:, [classes.index(o) for o in OUTCOME_ORDER]]
        return self.cache[cache_key]

    def evaluate(self, groups):
        rows = []
        for season in EVAL_SEASONS:
            for key in self.frames:
                earlier = range(FIRST_HELD_OUT, season)
                stacked = np.vstack([self.raw(groups, key, s) for s in earlier])
                codes = np.concatenate([outcome_codes(self.season(key, s)['result']) for s in earlier])
                p = adjust_draws(self.raw(groups, key, season), DRAW_INDEX, fit_draw_factor(stacked, codes, DRAW_INDEX))
                test = self.season(key, season)
                truth = outcome_codes(test['result'])
                losses = -np.log(np.clip(p[np.arange(len(truth)), truth], 1e-15, 1.0))
                for loss, picked, code in zip(losses, p.argmax(axis=1), truth):
                    rows.append({'league': key, 'season': season, 'loss': loss, 'hit': picked == code})
        return pd.DataFrame(rows)


VARIANTS = [(), ('evenness',), ('elo speeds',), ('form windows',), ('league context',),
            ('evenness', 'elo speeds'), ('evenness', 'league context'), tuple(GROUPS)]


def main():
    study = Study()
    results = {v: study.evaluate(v) for v in VARIANTS}
    reference = results[()]
    rng = np.random.default_rng(5)
    print(f"Pooled model, five leagues, {len(reference):,} held-out matches. Reference log loss {reference['loss'].mean():.4f}, "
          f"accuracy {reference['hit'].mean() * 100:.2f}%")
    for variant in VARIANTS[1:]:
        r = results[variant]
        difference = r['loss'].values - reference['loss'].values
        means = np.array([difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(4000)])
        full = (r[r['season'] < 2026].groupby(['league', 'season'])['loss'].mean()
                - reference[reference['season'] < 2026].groupby(['league', 'season'])['loss'].mean())
        by_league = r.groupby('league')['loss'].mean() - reference.groupby('league')['loss'].mean()
        print(f"{' + '.join(variant):52s} {difference.mean():+.4f}  95% [{np.percentile(means, 2.5):+.4f}, {np.percentile(means, 97.5):+.4f}]"
              f"  worst {full.max():+.4f}  accuracy {r['hit'].mean() * 100:.2f}%")
        print('      ' + ', '.join(f'{k} {v:+.4f}' for k, v in by_league.items()))


if __name__ == '__main__':
    main()
