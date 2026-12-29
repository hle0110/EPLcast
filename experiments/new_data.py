import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from features import load_data, engineer_features, FEATURE_COLUMNS, STRENGTH_COLUMNS, expected_goals
from insights import outcome_codes
from leagues import LEAGUES, league_path
from main import MODEL_C, FIRST_TRAINING_SEASON, FIRST_HELD_OUT_SEASON
from models import BlendedMatchModel, adjust_draws, fit_draw_factor
from simulate import OUTCOME_ORDER

SOURCE = os.environ.get('NEW_DATA', '')
CODES = {'premier-league': ('GB1', 'England', 'Premier League'), 'serie-a': ('IT1', 'Italy', 'Serie A'),
         'laliga': ('ES1', 'Spain', 'La Liga'), 'bundesliga': ('L1', 'Germany', 'Bundesliga'),
         'ligue-1': ('FR1', 'France', 'Ligue 1')}
OWN = [c for c in FEATURE_COLUMNS if c not in STRENGTH_COLUMNS]
POOLED = OWN + STRENGTH_COLUMNS
EVAL_SEASONS = [2023, 2024, 2025, 2026]
DRAW = OUTCOME_ORDER.index('draw')
SQUAD = 18
MIN_SHARED = 5
WORKERS = 6


def match_clubs(ours, theirs):
    left = ours.assign(key=ours['match_date'].dt.strftime('%Y-%m-%d'))[['key', 'home_team_name', 'away_team_name', 'home_team_score', 'away_team_score']]
    joined = left.merge(theirs, left_on=['key', 'home_team_score', 'away_team_score'], right_on=['date', 'hg', 'ag'])
    pairs = pd.concat([joined[['home_team_name', 'home']].set_axis(['ours', 'theirs'], axis=1),
                       joined[['away_team_name', 'away']].set_axis(['ours', 'theirs'], axis=1)])
    counts = pairs.value_counts().reset_index()
    best = counts.drop_duplicates('theirs')
    best = best[best['count'] >= MIN_SHARED]
    return dict(zip(best['theirs'], best['ours']))


def add_xg(frame, key):
    source = pd.read_csv(os.path.join(SOURCE, 'xg.csv'))
    _, country, league = CODES[key]
    source = source[(source['country'] == country) & (source['league'] == league)].dropna(subset=['xg_home', 'xg_away'])
    source = source.rename(columns={'match_date': 'date', 'home_team': 'home', 'away_team': 'away', 'home_score': 'hg', 'away_score': 'ag'})
    source['date'] = source['date'].str[:10]
    top = frame[frame['tier'] == 1]
    names = match_clubs(top, source[['date', 'home', 'away', 'hg', 'ag']])
    table = {(names.get(r.home), names.get(r.away), r.season_year): (r.xg_home, r.xg_away) for r in source.itertuples()}
    found = [table.get((h, a, s)) if t == 1 else None for h, a, s, t in
             zip(frame['home_team_name'], frame['away_team_name'], frame['season'], frame['tier'])]
    frame['new_xg_home'] = [v[0] if v else np.nan for v in found]
    frame['new_xg_away'] = [v[1] if v else np.nan for v in found]
    return frame


def club_values():
    values = pd.read_csv(os.path.join(SOURCE, 'player_valuations.csv.gz'), usecols=['player_id', 'date', 'market_value_in_eur'])
    moves = pd.read_csv(os.path.join(SOURCE, 'transfers.csv.gz'), usecols=['player_id', 'transfer_date', 'to_club_id']).set_axis(['player_id', 'date', 'club'], axis=1)
    played = pd.read_csv(os.path.join(SOURCE, 'appearances.csv.gz'), usecols=['player_id', 'date', 'player_club_id'])
    played = played.rename(columns={'player_club_id': 'club'})
    played = played.sort_values('date').drop_duplicates(['player_id', 'club', 'date'])
    where = pd.concat([moves, played[['player_id', 'date', 'club']]], ignore_index=True)
    return values.dropna().sort_values('date'), where.dropna().sort_values('date', kind='mergesort')


def squad_value(values, where, day):
    start = f'{int(day[:4]) - 1}{day[4:]}'
    latest = values[values['date'] < day].drop_duplicates('player_id', keep='last')
    club = where[(where['date'] < day) & (where['date'] >= f'{int(day[:4]) - 4}{day[4:]}')].drop_duplicates('player_id', keep='last')
    merged = latest[latest['date'] >= f'{int(day[:4]) - 2}{day[4:]}'].merge(club[['player_id', 'club']], on='player_id')
    merged = merged.sort_values('market_value_in_eur', ascending=False)
    top = merged[merged.groupby('club').cumcount() < SQUAD]
    return top.groupby('club')['market_value_in_eur'].sum()


def add_values(frame, key, values, where, cache):
    games = pd.read_csv(os.path.join(SOURCE, 'games.csv.gz'), low_memory=False)
    games = games[games['competition_id'] == CODES[key][0]]
    theirs = games.rename(columns={'home_club_id': 'home', 'away_club_id': 'away', 'home_club_goals': 'hg', 'away_club_goals': 'ag'})
    names = match_clubs(frame[frame['tier'] == 1], theirs[['date', 'home', 'away', 'hg', 'ag']])
    ids = {}
    for club_id, name in names.items():
        ids.setdefault(name, club_id)
    for tag, month in (('july', '07-06'), ('winter', None)):
        home, away = np.full(len(frame), np.nan), np.full(len(frame), np.nan)
        for i, (h, a, s, t, d) in enumerate(zip(frame['home_team_name'], frame['away_team_name'], frame['season'], frame['tier'], frame['match_date'])):
            if t != 1:
                continue
            day = f'{s}-07-06' if tag == 'july' else (d.strftime('%Y-%m') + '-01' if d >= pd.Timestamp(s, 9, 1) else f'{s}-08-01')
            if day not in cache:
                cache[day] = squad_value(values, where, day)
            home[i], away[i] = cache[day].get(ids.get(h), np.nan), cache[day].get(ids.get(a), np.nan)
        frame[f'value_{tag}_known'] = (np.isfinite(home) & np.isfinite(away)).astype(float)
        frame[f'value_{tag}'] = np.nan_to_num(np.log(home) - np.log(away))
    return frame


def implied_goals(frame):
    grid = np.linspace(-2.6, 2.6, 261)
    goals = np.arange(11)
    factorial = np.cumprod(np.r_[1, np.arange(1, 11)])
    totals = np.linspace(1.8, 4.2, 25)
    odds = 1 / frame[['odds_home', 'odds_draw', 'odds_away']].to_numpy(float)
    book = odds / odds.sum(1, keepdims=True)
    cells, rates = [], []
    for total in totals:
        for gap in grid:
            home, away = (total + gap) / 2, (total - gap) / 2
            if min(home, away) < 0.15:
                continue
            joint = np.outer(np.exp(-home) * home ** goals / factorial, np.exp(-away) * away ** goals / factorial)
            cells.append((np.tril(joint, -1).sum(), np.trace(joint)))
            rates.append((home, away))
    cells, rates = np.array(cells), np.array(rates)
    out = np.full((len(frame), 2), np.nan)
    for i in np.nonzero(np.isfinite(book).all(1))[0]:
        out[i] = rates[((cells - book[i, :2]) ** 2).sum(1).argmin()]
    return out


def ratings(frame, home_signal, away_signal, rate, other_rate=0.005):
    attack, defence = {}, {}
    before = np.empty((len(frame), 2))
    rows = zip(frame['home_team_name'], frame['away_team_name'], frame['home_team_score'], frame['away_team_score'], home_signal, away_signal)
    for i, (home, away, hg, ag, hs, as_) in enumerate(rows):
        for team in (home, away):
            attack.setdefault(team, 0.0)
            defence.setdefault(team, 0.0)
        eh, ea = expected_goals(attack[home], defence[home], attack[away], defence[away])
        before[i] = np.log(eh), np.log(ea)
        known = np.isfinite(hs)
        step = rate if known else other_rate
        a = np.clip(((hs if known else hg) - eh) / 1.5, -3, 3)
        b = np.clip(((as_ if known else ag) - ea) / 1.5, -3, 3)
        attack[home] += step * a
        defence[away] -= step * a
        attack[away] += step * b
        defence[home] -= step * b
    return before


SHOT_COLUMNS = ['on', 'off', 'corners']


def shot_table(frame, side):
    return pd.DataFrame({'on': frame[f'{side}_shots_on_target'], 'off': frame[f'{side}_shots'] - frame[f'{side}_shots_on_target'],
                         'corners': frame[f'{side}_corners'], 'home': float(side == 'home'),
                         'xg': frame[f'new_xg_{side}'], 'goals': frame[f'{side}_team_score']}, index=frame.index)


def estimated_xg(frame, weights, real_from='2000-01-01'):
    out = []
    usable = (frame['match_date'] >= real_from).to_numpy()
    for side in ('home', 'away'):
        t = shot_table(frame, side)
        guess = t[SHOT_COLUMNS + ['home']].to_numpy(float) @ weights[:-1] + weights[-1]
        guess = np.where(np.isfinite(guess), guess, t['goals'])
        out.append(np.where(np.isfinite(t['xg']) & usable, t['xg'], guess))
    return out


def fit_shot_weights(frames):
    rows = pd.concat([shot_table(f[(f['tier'] == 1) & (f['match_date'] < '2023-07-01')], side) for f in frames for side in ('home', 'away')]).dropna()
    x = np.c_[rows[SHOT_COLUMNS + ['home']].to_numpy(float), np.ones(len(rows))]
    weights = np.linalg.lstsq(x, rows['xg'].to_numpy(float), rcond=None)[0]
    print(f"Shot weights from {len(rows):,} team matches before July 2023: {weights.round(3)}, correlation with xG "
          f"{np.corrcoef(x @ weights, rows['xg'])[0, 1]:.2f}")
    return weights


def rolling(frame, home_for, away_for, window):
    n = len(frame)
    long = pd.DataFrame({'team': np.r_[frame['home_team_name'], frame['away_team_name']], 'date': np.r_[frame['match_date'], frame['match_date']],
                         'row': np.r_[np.arange(n), np.arange(n)], 'side': np.repeat([0, 1], n),
                         'f': np.r_[home_for, away_for], 'a': np.r_[away_for, home_for]}).sort_values(['team', 'date', 'row'], kind='mergesort')
    out = {}
    for c in ('f', 'a'):
        long[c + 'r'] = long.groupby('team')[c].transform(lambda v: v.shift(1).rolling(window, min_periods=1).mean()).fillna(1.35)
        for side, tag in ((0, 'home'), (1, 'away')):
            part = long[long['side'] == side].set_index('row')[c + 'r'].sort_index()
            out[f'{tag}_xgform_{c}_{window}'] = part.to_numpy()
    return out


def second_round(frame, weights):
    extra = {}
    hx, ax = estimated_xg(frame, weights)
    for rate in (0.005, 0.01, 0.015, 0.02, 0.03):
        r = ratings(frame, hx, ax, rate)
        extra[f'pxg_{rate}_h'], extra[f'pxg_{rate}_a'] = r[:, 0], r[:, 1]
    shots_home, shots_away = estimated_xg(frame, weights, '2100-01-01')
    for rate in (0.01, 0.02, 0.03):
        r = ratings(frame, shots_home, shots_away, rate)
        extra[f'est_{rate}_h'], extra[f'est_{rate}_a'] = r[:, 0], r[:, 1]
    hg, ag = frame['home_team_score'].to_numpy(float), frame['away_team_score'].to_numpy(float)
    for share in (0.7, 0.85):
        for rate in (0.02, 0.03):
            r = ratings(frame, share * hx + (1 - share) * hg, share * ax + (1 - share) * ag, rate)
            extra[f'mix{share}_{rate}_h'], extra[f'mix{share}_{rate}_a'] = r[:, 0], r[:, 1]
    for rate in (0.005, 0.01, 0.02):
        r = ratings(frame, hg, ag, rate)
        extra[f'goal_{rate}_h'], extra[f'goal_{rate}_a'] = r[:, 0], r[:, 1]
    market = implied_goals(frame)
    for rate in (0.2, 0.3, 0.45):
        r = ratings(frame, market[:, 0], market[:, 1], rate)
        extra[f'market_{rate}_h'], extra[f'market_{rate}_a'] = r[:, 0], r[:, 1]
    for window in (9, 19):
        extra.update(rolling(frame, hx, ax, window))
    return pd.concat([frame, pd.DataFrame(extra, index=frame.index)], axis=1)


def add_rest(frame, uefa):
    last, rest = {}, np.full((len(frame), 2), 7.0)
    midweek = {}
    for r in uefa.itertuples():
        midweek.setdefault(r.club, []).append(r.day)
    midweek = {k: np.sort(np.array(v, dtype='datetime64[D]')) for k, v in midweek.items()}
    europe = np.zeros((len(frame), 2))
    for i, (h, a, d) in enumerate(zip(frame['home_team_name'], frame['away_team_name'], frame['match_date'].values.astype('datetime64[D]'))):
        for side, team in enumerate((h, a)):
            if team in last:
                rest[i, side] = min(7, (d - last[team]).astype(int))
            days = midweek.get(team)
            if days is not None:
                spot = np.searchsorted(days, d)
                if spot and (d - days[spot - 1]).astype(int) <= 4:
                    europe[i, side] = 1.0
            last[team] = d
    frame['home_europe'], frame['away_europe'] = europe[:, 0], europe[:, 1]
    frame['rest_gap'] = np.minimum(rest[:, 0], np.where(europe[:, 0] == 1, 3, 7)) - np.minimum(rest[:, 1], np.where(europe[:, 1] == 1, 3, 7))
    return frame


def build(key):
    frame, _ = engineer_features(load_data(os.path.join(ROOT, league_path('data', LEAGUES[key], 'matches.csv'))))
    before = ratings(frame, frame['home_team_score'].to_numpy(float), frame['away_team_score'].to_numpy(float), 0.005)
    frame[STRENGTH_COLUMNS[0]], frame[STRENGTH_COLUMNS[1]] = before[:, 0], before[:, 1]
    frame = add_xg(frame, key)
    values, where = club_values()
    frame = add_values(frame, key, values, where, {})
    uefa = pd.read_csv(os.path.join(ROOT, 'data', 'uefa', 'matches.csv'))
    days = uefa['kickoff_utc'].str[:10]
    uefa = pd.concat([pd.DataFrame({'club': uefa[side], 'day': days}) for side in ('home', 'away')])
    frame = add_rest(frame, uefa)
    extra = {}
    hg, ag = frame['home_team_score'].to_numpy(float), frame['away_team_score'].to_numpy(float)
    for weight in (0.5, 0.7, 1.0):
        for rate in (0.005, 0.01, 0.02):
            r = ratings(frame, weight * frame['new_xg_home'] + (1 - weight) * hg, weight * frame['new_xg_away'] + (1 - weight) * ag, rate)
            extra[f'xg{weight}_{rate}_h'], extra[f'xg{weight}_{rate}_a'] = r[:, 0], r[:, 1]
    market = implied_goals(frame)
    for rate in (0.02, 0.05, 0.1, 0.15):
        r = ratings(frame, market[:, 0], market[:, 1], rate)
        extra[f'market_{rate}_h'], extra[f'market_{rate}_a'] = r[:, 0], r[:, 1]
    frame = pd.concat([frame, pd.DataFrame(extra, index=frame.index)], axis=1)
    frame['league'] = key
    return frame


def evaluate(job):
    name, add, own = job
    data = pd.read_pickle(os.path.join(SOURCE, 'frames.pkl'))
    data = data[data['season'] >= FIRST_TRAINING_SEASON]
    keys = ['premier-league'] if own else list(LEAGUES)
    if own:
        data = data[data['league'] == 'premier-league']
    columns = [c for c in (OWN if own else POOLED) if '-' + c not in add] + [c for c in add if c[0] != '-']
    raw, rows = {}, []
    for season in range(FIRST_HELD_OUT_SEASON, EVAL_SEASONS[-1] + 1):
        for key in keys:
            test = data[(data['league'] == key) & (data['tier'] == 1) & (data['season'] == season)]
            train = data[data['match_date'] < test['match_date'].min()]
            model = BlendedMatchModel(C=MODEL_C).fit(train[columns], train['result'], train['home_team_score'], train['away_team_score'])
            order = [list(model.classes_).index(o) for o in OUTCOME_ORDER]
            raw[key, season] = model.predict_proba(test[columns])[:, order], outcome_codes(test['result'])
            if season < EVAL_SEASONS[0]:
                continue
            earlier = [raw[key, s] for s in range(FIRST_HELD_OUT_SEASON, season)]
            factor = fit_draw_factor(np.vstack([e[0] for e in earlier]), np.concatenate([e[1] for e in earlier]), DRAW)
            p, truth = adjust_draws(raw[key, season][0], DRAW, factor), raw[key, season][1]
            rows.append(pd.DataFrame({'league': key, 'season': season, 'loss': -np.log(np.clip(p[np.arange(len(truth)), truth], 1e-15, 1)),
                                      'hit': p.argmax(1) == truth}))
    return name, own, pd.concat(rows, ignore_index=True)


def pair(name):
    return [f'{name}_h', f'{name}_a']


FORM = {w: [f'{t}_xgform_{c}_{w}' for t in ('home', 'away') for c in ('f', 'a')] for w in (9, 19)}
SOT = ['-home_form_sot_for', '-home_form_sot_against', '-away_form_sot_for', '-away_form_sot_against']
VALUE = ['value_winter', 'value_winter_known']
FIRST = {'squad value July': ['value_july', 'value_july_known'], 'squad value monthly': VALUE,
         'europe midweek': ['home_europe', 'away_europe'], 'rest gap': ['rest_gap'],
         **{f'xg {w} {r}': pair(f'xg{w}_{r}') for w in (0.5, 0.7, 1.0) for r in (0.005, 0.01, 0.02)},
         **{f'past odds {r}': pair(f'market_{r}') for r in (0.02, 0.05, 0.1, 0.15)}}
SECOND = {**{f'goals only {r}': pair(f'goal_{r}') for r in (0.005, 0.01, 0.02)},
          **{f'shot xg {r}': pair(f'pxg_{r}') for r in (0.005, 0.01, 0.015, 0.02, 0.03)},
          'shot xg .01+form9': pair('pxg_0.01') + FORM[9], 'shot xg .01+form19': pair('pxg_0.01') + FORM[19],
          'shot xg .01 no sot': pair('pxg_0.01') + SOT, 'xg form9 for sot': FORM[9] + SOT,
          'shot xg .01+value': pair('pxg_0.01') + VALUE,
          **{f'past odds {r}': pair(f'market_{r}') for r in (0.15, 0.2, 0.3, 0.45)},
          'odds .2+shot xg': pair('market_0.2') + pair('pxg_0.01'), 'odds .2+value': pair('market_0.2') + VALUE}
GOALS = ['-' + c for c in STRENGTH_COLUMNS]
THIRD = {**{f'shot xg {r}': pair(f'pxg_{r}') for r in (0.015, 0.02, 0.03)},
         **{f'replace {r}': pair(f'pxg_{r}') + GOALS for r in (0.01, 0.015, 0.02, 0.03)},
         **{f'mix {m} {r} replace': pair(f'mix{m}_{r}') + GOALS for m in (0.7, 0.85) for r in (0.02, 0.03)},
         **{f'shots only {r} repl': pair(f'est_{r}') + GOALS for r in (0.01, 0.02, 0.03)},
         **{f'shots only {r} add': pair(f'est_{r}') for r in (0.02,)},
         'odds .3 replace': pair('market_0.3') + GOALS, 'odds .3+xg .02': pair('market_0.3') + pair('pxg_0.02')}
VARIANTS = {'base': [], **(FIRST if '--first' in sys.argv else SECOND if '--second' in sys.argv else THIRD)}


def report(results):
    rng = np.random.default_rng(5)
    for own in (False, True):
        base = results['base', own]
        print(f"\n{'Premier League own model' if own else 'Pooled model'}: {len(base):,} matches, log loss {base['loss'].mean():.4f}, accuracy {base['hit'].mean() * 100:.2f}%  "
              + ' '.join(f'{k} {v:.4f}' for k, v in base.groupby('league')['loss'].mean().items()))
        for (name, which), r in results.items():
            if which != own or name == 'base':
                continue
            d = r['loss'].values - base['loss'].values
            means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
            seasons = r.assign(d=d).groupby(['league', 'season'])['d'].mean()
            full = seasons[seasons.index.get_level_values('season') < 2026]
            print(f"{name:20s} {d.mean():+.4f} [{np.percentile(means, 2.5):+.4f},{np.percentile(means, 97.5):+.4f}] worst {full.max():+.4f} acc {r['hit'].mean() * 100:.2f}  "
                  + ' '.join(f'{s}:{v:+.4f}' for s, v in r.assign(d=d).groupby('season')['d'].mean().items()) + '  '
                  + ' '.join(f'{k[:3]}{v:+.4f}' for k, v in r.assign(d=d).groupby('league')['d'].mean().items()))


def main():
    if not SOURCE:
        raise SystemExit('Set NEW_DATA to the folder holding xg.csv and the Transfermarkt files')
    path = os.path.join(SOURCE, 'frames.pkl')
    with ProcessPoolExecutor(WORKERS) as pool:
        if '--rebuild' in sys.argv or not os.path.exists(path):
            frames = list(pool.map(build, LEAGUES))
            weights = fit_shot_weights(frames)
            pd.concat(pool.map(second_round, frames, [weights] * len(frames)), ignore_index=True).to_pickle(path)
        jobs = [(name, add, own) for own in (False, True) for name, add in VARIANTS.items()]
        report({(name, own): r for name, own, r in pool.map(evaluate, jobs)})


if __name__ == '__main__':
    main()
