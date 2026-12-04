import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from features import load_data, engineer_features, FEATURE_COLUMNS
from models import ScaledLogisticModel, adjust_draws, fit_draw_factor
from simulate import OUTCOME_ORDER
from insights import outcome_codes, bookmaker_probabilities
from leagues import LEAGUES, league_path
from main import MODEL_C, FIRST_TRAINING_SEASON, training_rows

EVAL_SEASONS = [2023, 2024, 2025, 2026]
FIRST_HELD_OUT = FIRST_TRAINING_SEASON + 1
DRAW_INDEX = OUTCOME_ORDER.index('draw')
RATES = [0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]
CARRY = [1.0, 0.8]
SOURCES = {'goals': ('home_team_score', 'away_team_score', 1.50, 1.20),
           'sot': ('home_shots_on_target', 'away_shots_on_target', 4.80, 4.00)}
ODDS = ['odds_home', 'odds_draw', 'odds_away']
MAX_SEASON_WORSENING = 0.005


def strength_features(df, source, rate, carry):
    home_column, away_column, home_base, away_base = SOURCES[source]
    attack, defence, last_season = {}, {}, {}
    out = np.empty((len(df), 2))
    scale = home_base
    rows = df[['season', 'home_team_name', 'away_team_name', home_column, away_column]].itertuples(index=False, name=None)
    for i, (season, home, away, hv, av) in enumerate(rows):
        for team in (home, away):
            if last_season.get(team, season) != season:
                attack[team] *= carry
                defence[team] *= carry
            last_season[team] = season
            attack.setdefault(team, 0.0)
            defence.setdefault(team, 0.0)
        expected_home = home_base * np.exp(attack[home] - defence[away])
        expected_away = away_base * np.exp(attack[away] - defence[home])
        out[i] = np.log(expected_home), np.log(expected_away)
        error_home = float(np.clip((hv - expected_home) / scale, -3.0, 3.0))
        error_away = float(np.clip((av - expected_away) / scale, -3.0, 3.0))
        attack[home] += rate * error_home
        defence[away] -= rate * error_home
        attack[away] += rate * error_away
        defence[home] -= rate * error_away
    return out


def load_leagues():
    frames = {}
    for key, league in LEAGUES.items():
        df, _ = engineer_features(load_data(os.path.join(ROOT, league_path('data', league, 'matches.csv'))))
        df['league'] = key
        for other in LEAGUES:
            df[f'is_{other}'] = float(other == key)
        for source in SOURCES:
            for rate in RATES:
                for carry in CARRY:
                    values = strength_features(df, source, rate, carry)
                    df[f'{source}_h_{rate}_{carry}'] = values[:, 0]
                    df[f'{source}_a_{rate}_{carry}'] = values[:, 1]
        frames[key] = df
    return frames


LEAGUE_MARKERS = [f'is_{key}' for key in LEAGUES]


def columns_for(sources, params):
    columns = list(FEATURE_COLUMNS) + (LEAGUE_MARKERS if 'league' in sources else [])
    for source in (s for s in sources if s != 'league'):
        rate, carry = params[source]
        columns += [f'{source}_h_{rate}_{carry}', f'{source}_a_{rate}_{carry}']
    return columns


class Study:
    def __init__(self, frames):
        self.frames = frames
        self.everything = pd.concat(frames.values(), ignore_index=True)
        self.cache = {}

    def season(self, key, season):
        df = self.frames[key]
        return df[(df['tier'] == 1) & (df['season'] == season)]

    def raw(self, key, season, columns, pooled):
        cache_key = (key, season, tuple(columns), pooled)
        if cache_key not in self.cache:
            test = self.season(key, season)
            cutoff = test['match_date'].min()
            source = self.everything if pooled else self.frames[key]
            train = training_rows(source[source['match_date'] < cutoff])
            assert train['match_date'].max() < cutoff
            model = ScaledLogisticModel(C=MODEL_C)
            model.fit(train[columns], train['result'])
            classes = list(model.classes_)
            self.cache[cache_key] = model.predict_proba(test[columns])[:, [classes.index(o) for o in OUTCOME_ORDER]]
        return self.cache[cache_key]

    def choose(self, source, season, pooled):
        earlier = [s for s in range(FIRST_HELD_OUT, season)]
        scores = []
        for rate in RATES:
            for carry in CARRY:
                columns = columns_for([source], {source: (rate, carry)})
                losses = [self.losses(self.raw(k, s, columns, pooled), self.season(k, s)) for k in self.frames for s in earlier]
                scores.append((np.concatenate(losses).mean(), rate, carry))
        best = min(scores)
        return best[1], best[2]

    @staticmethod
    def losses(p, test):
        codes = outcome_codes(test['result'])
        return -np.log(np.clip(p[np.arange(len(codes)), codes], 1e-15, 1.0))

    def calibrated(self, key, season, sources, pooled, params):
        columns = columns_for(sources, params)
        earlier = [s for s in range(FIRST_HELD_OUT, season)]
        stacked = np.vstack([self.raw(key, s, columns, pooled) for s in earlier])
        codes = np.concatenate([outcome_codes(self.season(key, s)['result']) for s in earlier])
        factor = fit_draw_factor(stacked, codes, DRAW_INDEX)
        return adjust_draws(self.raw(key, season, columns, pooled), DRAW_INDEX, factor)


VARIANTS = [('baseline', [], False), ('goal strengths', ['goals'], False), ('shot strengths', ['sot'], False),
            ('both strengths', ['goals', 'sot'], False), ('pooled leagues', [], True),
            ('pooled + goal strengths', ['goals'], True), ('pooled + shot strengths', ['sot'], True),
            ('pooled + both strengths', ['goals', 'sot'], True),
            ('pooled + goals + league', ['goals', 'league'], True)]


def evaluate(study):
    rows = []
    chosen = {}
    for name, sources, pooled in VARIANTS:
        for season in EVAL_SEASONS:
            params = {source: study.choose(source, season, pooled) for source in sources if source != 'league'}
            chosen[(name, season)] = params
            for key in study.frames:
                test = study.season(key, season)
                p = study.calibrated(key, season, sources, pooled, params)
                codes = outcome_codes(test['result'])
                for loss, picked, code, row in zip(study.losses(p, test), p.argmax(axis=1), codes, p):
                    rows.append({'variant': name, 'league': key, 'season': season, 'loss': loss, 'hit': picked == code,
                                 'brier': float(((row - np.eye(3)[code]) ** 2).sum())})
    for season in EVAL_SEASONS:
        for key in study.frames:
            test = study.season(key, season)
            priced = test[ODDS].notna().all(axis=1)
            p = bookmaker_probabilities(test[priced])
            codes = outcome_codes(test[priced]['result'])
            for loss, picked, code, row in zip(study.losses(p, test[priced]), p.argmax(axis=1), codes, p):
                rows.append({'variant': 'bookmakers', 'league': key, 'season': season, 'loss': loss, 'hit': picked == code,
                             'brier': float(((row - np.eye(3)[code]) ** 2).sum())})
    return pd.DataFrame(rows), chosen


def main():
    study = Study(load_leagues())
    results, chosen = evaluate(study)
    summary = results.groupby('variant')[['loss', 'brier', 'hit']].mean()
    summary['matches'] = results.groupby('variant').size()
    order = [name for name, _, _ in VARIANTS] + ['bookmakers']
    print('Five leagues, held out 2023-24 onward, draw-calibrated, settings chosen on earlier seasons only')
    print(summary.loc[order].round(4).to_string())
    base = results[results['variant'] == 'baseline']
    rng = np.random.default_rng(1)
    print('\nChange in log loss against baseline (negative is better)')
    for name in order[1:-1]:
        other = results[results['variant'] == name]
        difference = other['loss'].values - base['loss'].values
        means = np.array([difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(4000)])
        low, high = np.percentile(means, [2.5, 97.5])
        by_league = other.groupby('league')['loss'].mean() - base.groupby('league')['loss'].mean()
        full = (other[other['season'] < 2026].groupby(['league', 'season'])['loss'].mean()
                - base[base['season'] < 2026].groupby(['league', 'season'])['loss'].mean())
        verdict = 'passes' if difference.mean() < 0 and full.max() <= MAX_SEASON_WORSENING else 'fails'
        print(f"  {name:26s} {difference.mean():+.4f}  95% [{low:+.4f}, {high:+.4f}]  worst league-season {full.max():+.4f} "
              f"{full.idxmax()}  better in {(full < 0).sum()}/{len(full)}  {verdict}")
        print('      by league: ' + ', '.join(f'{k} {v:+.4f}' for k, v in by_league.items()))
    print('\nAccuracy by league')
    print(results.pivot_table(index='variant', columns='league', values='hit').loc[order].round(4).to_string())
    print('\nSettings chosen for 2026-27:', {name: chosen[(name, 2026)] for name, sources, _ in VARIANTS if sources})


if __name__ == '__main__':
    main()
