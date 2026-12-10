import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_ideas as fi
import uefa_model as um
from leagues import LEAGUES
from team_name_map import canonical_name
from uefa_data import DOMESTIC_PATH, MATCHES_PATH

DIVISION_LEAGUE = {'E0': 'premier-league', 'I1': 'serie-a', 'SP1': 'laliga', 'D1': 'bundesliga', 'F1': 'ligue-1'}
fi.GROUPS = {'european boost': ['euro_boost_diff'], 'european rating': ['euro_rating_diff']}


def domestic_ratings(domestic, matches, with_europe):
    europe = matches.assign(neutral=um.neutral_flags(matches)).dropna(subset=['hg', 'ag'])
    if not with_europe:
        europe = europe.iloc[0:0]
    events = pd.concat([
        pd.DataFrame({'date': domestic['date'].astype(str), 'kind': 0, 'league': domestic['league'], 'home': domestic['home'],
                      'away': domestic['away'], 'hg': domestic['hg'], 'ag': domestic['ag'], 'neutral': False,
                      'row': domestic.index}),
        pd.DataFrame({'date': europe['kickoff_utc'].str[:10], 'kind': 1, 'league': '', 'home': europe['home'].map(um.rating_name),
                      'away': europe['away'].map(um.rating_name), 'hg': europe['hg'], 'ag': europe['ag'],
                      'neutral': europe['neutral'], 'row': -1}),
    ]).sort_values(['date', 'kind'], kind='mergesort')
    dev, league_of, level, seen = {}, {}, {}, {}
    before = {}
    for date, kind, league, home, away, hg, ag, neutral, row in events.itertuples(index=False):
        date = pd.Timestamp(date)
        if kind == 0:
            for club in (home, away):
                if club not in dev or league_of.get(club) != league:
                    members = [dev[c] for c, lg in league_of.items() if lg == league and c != club and (date - seen[c]).days < 400]
                    dev[club] = (np.mean(members) - um.PROMOTED_GAP) if members else 0.0
                    league_of[club] = league
                    level.setdefault(league, 0.0)
                seen[club] = date
            before[row] = (dev[home], dev[away])
            change = um.K_DOMESTIC * (1 + um.MARGIN_MULTIPLIER * np.log1p(abs(hg - ag))) * (
                um._result(hg, ag) - um._expected(dev[home] + um.HOME_DOMESTIC - dev[away]))
            dev[home] += change
            dev[away] -= change
            continue
        for club in (home, away):
            if club not in dev:
                dev[club], league_of[club], seen[club] = 0.0, None, date
        strength = [dev[c] + (level[league_of[c]] if league_of[c] else um.UNRATED_LEAGUE_LEVEL) for c in (home, away)]
        scale = 1 + um.MARGIN_MULTIPLIER * np.log1p(abs(hg - ag))
        surprise = um._result(hg, ag) - um._expected(strength[0] - strength[1] + (0 if neutral else um.HOME_EUROPE))
        dev[home] += um.K_EUROPE * scale * surprise
        dev[away] -= um.K_EUROPE * scale * surprise
        for club, sign in ((home, 1), (away, -1)):
            if league_of[club]:
                level[league_of[club]] += sign * um.K_LEAGUE * scale * surprise
    return before


def attach(study):
    domestic = pd.read_csv(os.path.join(ROOT, DOMESTIC_PATH))
    domestic = domestic[domestic['league'].isin(DIVISION_LEAGUE)].reset_index(drop=True)
    matches = pd.read_csv(os.path.join(ROOT, MATCHES_PATH))
    with_europe = domestic_ratings(domestic, matches, True)
    without = domestic_ratings(domestic, matches, False)
    domestic['boost'] = [(with_europe[i][0] - without[i][0]) - (with_europe[i][1] - without[i][1]) for i in domestic.index]
    domestic['rating'] = [with_europe[i][0] - with_europe[i][1] for i in domestic.index]
    for key, frame in study.frames.items():
        names = LEAGUES[key]['names']
        own = domestic[domestic['league'].map(DIVISION_LEAGUE) == key]
        lookup = {(d, names.get(h, canonical_name(h)), names.get(a, canonical_name(a))): (b, r)
                  for d, h, a, b, r in zip(own['date'], own['home'], own['away'], own['boost'], own['rating'])}
        keys = zip(pd.to_datetime(frame['match_date']).dt.strftime('%Y-%m-%d'), frame['home_team_name'], frame['away_team_name'])
        found = [lookup.get(k) for k in keys]
        top = (frame['tier'] == 1).values
        matched = sum(1 for f, t in zip(found, top) if t and f is not None)
        print(f"{key}: matched {matched} of {top.sum()} top-flight rows")
        frame['euro_boost_diff'] = [f[0] if f is not None else 0.0 for f in found]
        frame['euro_rating_diff'] = [f[1] if f is not None else e for f, e in zip(found, frame['elo_diff'])]
    study.pool = pd.concat(study.frames.values(), ignore_index=True)
    study.cache = {}


def main():
    study = fi.Study()
    attach(study)
    reference = study.evaluate(())
    rng = np.random.default_rng(5)
    print(f"reference log loss {reference['loss'].mean():.4f}, accuracy {reference['hit'].mean() * 100:.2f}% over {len(reference):,}")
    for variant in (('european boost',), ('european rating',)):
        r = study.evaluate(variant)
        difference = r['loss'].values - reference['loss'].values
        means = np.array([difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(4000)])
        print(f"{variant[0]:18s} {difference.mean():+.4f} 95% [{np.percentile(means, 2.5):+.4f}, {np.percentile(means, 97.5):+.4f}] "
              f"accuracy {r['hit'].mean() * 100:.2f}%")
        print('   log loss ' + ', '.join(f'{k} {v:+.4f}' for k, v in (r.groupby('league')['loss'].mean() - reference.groupby('league')['loss'].mean()).items()))
        print('   accuracy ' + ', '.join(f'{k} {v * 100:+.1f}' for k, v in (r.groupby('league')['hit'].mean() - reference.groupby('league')['hit'].mean()).items()))


if __name__ == '__main__':
    main()
