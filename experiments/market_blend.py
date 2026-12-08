import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from features import load_data, engineer_features, FEATURE_COLUMNS, STRENGTH_COLUMNS
from models import ScaledLogisticModel, adjust_draws, fit_draw_factor
from simulate import OUTCOME_ORDER
from insights import outcome_codes
from leagues import LEAGUES, league_path
from main import MODEL_C, FIRST_TRAINING_SEASON, training_rows

EVAL_SEASONS = [2023, 2024, 2025, 2026]
FIRST_HELD_OUT = FIRST_TRAINING_SEASON + 1
DRAW_INDEX = OUTCOME_ORDER.index('draw')
POOLED = [c for c in FEATURE_COLUMNS if c not in STRENGTH_COLUMNS] + STRENGTH_COLUMNS
OWN = [c for c in FEATURE_COLUMNS if c not in STRENGTH_COLUMNS]
WEIGHTS = np.round(np.arange(0.0, 1.0001, 0.05), 2)
PRE = ['odds_pre_home', 'odds_pre_draw', 'odds_pre_away']
CLOSING = ['odds_home', 'odds_draw', 'odds_away']


def devig(frame, columns):
    implied = 1.0 / frame[[columns[2], columns[1], columns[0]]].astype(float).values
    return implied / implied.sum(axis=1, keepdims=True)


def blend(model, market, w, how):
    if how == 'linear':
        return w * model + (1 - w) * market
    mixed = np.exp(w * np.log(np.clip(model, 1e-9, 1)) + (1 - w) * np.log(np.clip(market, 1e-9, 1)))
    return mixed / mixed.sum(axis=1, keepdims=True)


class Study:
    def __init__(self, root):
        self.frames = {}
        for key, league in LEAGUES.items():
            df, _ = engineer_features(load_data(os.path.join(root, league_path('data', league, 'matches.csv'))))
            df['league'] = key
            self.frames[key] = df
        self.pool = pd.concat(self.frames.values(), ignore_index=True)
        self.cache = {}

    def season(self, key, season):
        df = self.frames[key]
        return df[(df['tier'] == 1) & (df['season'] == season)]

    def model(self, key, season):
        if (key, season) not in self.cache:
            test = self.season(key, season)
            cutoff = test['match_date'].min()
            own = key == 'premier-league'
            columns = OWN if own else POOLED
            data = self.frames[key] if own else self.pool
            train = training_rows(data[data['match_date'] < cutoff])
            assert train['match_date'].max() < cutoff
            fitted = ScaledLogisticModel(C=MODEL_C).fit(train[columns], train['result'])
            classes = list(fitted.classes_)
            self.cache[(key, season)] = fitted.predict_proba(test[columns])[:, [classes.index(o) for o in OUTCOME_ORDER]]
        return self.cache[(key, season)]

    def calibrated(self, key, season):
        earlier = range(FIRST_HELD_OUT, season)
        if not len(earlier):
            return self.model(key, season)
        stacked = np.vstack([self.model(key, s) for s in earlier])
        codes = np.concatenate([outcome_codes(self.season(key, s)['result']) for s in earlier])
        return adjust_draws(self.model(key, season), DRAW_INDEX, fit_draw_factor(stacked, codes, DRAW_INDEX))

    def priced(self, key, season, columns):
        test = self.season(key, season)
        return test[columns].notna().all(axis=1).values

    def market(self, key, season, columns):
        test = self.season(key, season)
        have = self.priced(key, season, columns)
        out = np.full((len(test), 3), np.nan)
        if have.any():
            out[have] = devig(test[have], columns)
        return out

    @staticmethod
    def loss(p, test):
        codes = outcome_codes(test['result'])
        return -np.log(np.clip(p[np.arange(len(codes)), codes], 1e-15, 1.0))

    def choose(self, season, how):
        scores = []
        for w in WEIGHTS:
            parts = []
            for key in self.frames:
                for s in range(FIRST_HELD_OUT, season):
                    if s < 2019:
                        continue
                    test = self.season(key, s)
                    m = self.market(key, s, PRE)
                    ok = ~np.isnan(m[:, 0])
                    p = self.calibrated(key, s)
                    parts.append(self.loss(blend(p[ok], m[ok], w, how), test[ok]))
            scores.append((np.concatenate(parts).mean(), w))
        return min(scores)[1]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else ROOT
    study = Study(root)
    rows = []
    chosen = {}
    for season in EVAL_SEASONS:
        weights = {how: study.choose(season, how) for how in ('linear', 'log-linear')}
        chosen[season] = weights
        for key in study.frames:
            test = study.season(key, season)
            model = study.calibrated(key, season)
            pre = study.market(key, season, PRE)
            close = study.market(key, season, CLOSING)
            ok = ~np.isnan(pre[:, 0]) & ~np.isnan(close[:, 0])
            variants = {'model': model, 'pre-match odds': np.where(ok[:, None], pre, model),
                        'closing odds': np.where(ok[:, None], close, model)}
            for how in ('linear', 'log-linear'):
                variants[f'blend {how}'] = np.where(ok[:, None], blend(model, np.where(ok[:, None], pre, model), weights[how], how), model)
            codes = outcome_codes(test['result'])
            for name, p in variants.items():
                for i in np.nonzero(ok)[0]:
                    rows.append({'variant': name, 'league': key, 'season': season, 'loss': -np.log(max(p[i, codes[i]], 1e-15)),
                                 'hit': p[i].argmax() == codes[i]})
    results = pd.DataFrame(rows)
    order = ['model', 'blend linear', 'blend log-linear', 'pre-match odds', 'closing odds']
    summary = results.groupby('variant').agg(loss=('loss', 'mean'), hit=('hit', 'mean'), n=('loss', 'size'))
    print('Matches with both pre-match and closing odds, held out from 2023-24')
    print(summary.loc[order].round(4).to_string())
    print('weights on the model chosen on earlier seasons:', chosen)
    reference = results[results['variant'] == 'model']
    rng = np.random.default_rng(6)
    for name in order[1:]:
        other = results[results['variant'] == name]
        difference = other['loss'].values - reference['loss'].values
        means = np.array([difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(4000)])
        full = (other[other['season'] < 2026].groupby(['league', 'season'])['loss'].mean()
                - reference[reference['season'] < 2026].groupby(['league', 'season'])['loss'].mean())
        by_league = other.groupby('league')['loss'].mean() - reference.groupby('league')['loss'].mean()
        print(f"{name:18s} {difference.mean():+.4f}  95% [{np.percentile(means, 2.5):+.4f}, {np.percentile(means, 97.5):+.4f}]  "
              f"best league-season {full.min():+.4f} worst {full.max():+.4f}")
        print('      ' + ', '.join(f'{k} {v:+.4f}' for k, v in by_league.items()))


if __name__ == '__main__':
    main()
