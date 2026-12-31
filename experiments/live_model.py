import glob
import json
import os
import re
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from club_names import match_names

SOURCE = os.environ.get('LIVE_DATA', '')
CODES = {'eng.1': 'E0', 'ita.1': 'I1', 'esp.1': 'SP1', 'ger.1': 'D1', 'fra.1': 'F1'}
FIRST_HALF, SECOND_HALF = 45, 90
SLOTS = 92
SPAN = 10
ADDED_STEPS = 8
MIDDLE = SPAN
LEADS = [-2, -1, 0, 1, 2]
LAST_FIT_SEASON = 2023


def slot_of(text):
    minute, _, added = text.replace("'", '').partition('+')
    minute, added = int(minute), int(added or 0)
    if minute == FIRST_HALF and added:
        return 45, added
    if minute >= SECOND_HALF and added:
        return 91, added
    minute = min(max(minute, 1), 90)
    return (minute - 1 if minute <= 45 else minute), 0


def load():
    predictions = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(SOURCE, 'ht-*.csv'))], ignore_index=True)
    rows = [r for r in json.load(open(os.path.join(SOURCE, 'rows.json'))) if r['l'] in CODES and r['ok']]
    matches, missed = [], 0
    for code, division in CODES.items():
        ours = predictions[predictions['league'] == division]
        table = {(r.season, r.home_team_name, r.away_team_name): r for r in ours.itertuples()}
        theirs = [r for r in rows if r['l'] == code]
        names = {}
        for season in sorted(ours['season'].unique()):
            now = ours[ours['season'] == season]
            seen = {n for r in theirs if season_of(r['date']) == season for n in (r['home'], r['away'])}
            names[season] = match_names(seen, set(now['home_team_name']))
        for r in theirs:
            season = season_of(r['date'])
            key = (season, names.get(season, {}).get(r['home']), names.get(season, {}).get(r['away']))
            found = table.get(key)
            if found is None or (found.home_team_score, found.away_team_score) != tuple(r['score']):
                missed += 1
                continue
            matches.append((found, r['ev']))
    print(f'{len(matches):,} matches joined to held-out predictions, {missed} not joined (before the first held-out season or unmatched)')
    return matches


def season_of(date):
    year, month = int(date[:4]), int(date[5:7])
    return year if month >= 7 else year - 1


def tensors(matches):
    n = len(matches)
    goals, reds, added = np.zeros((n, SLOTS, 2)), np.zeros((n, SLOTS, 2)), []
    for i, (_, events) in enumerate(matches):
        for clock, kind, side in events:
            slot, extra = slot_of(clock)
            (goals if kind == 'g' else reds)[i, slot, side] += 1
            if kind == 'g' and extra:
                added.append((slot, extra))
    lead = np.cumsum(goals[:, :, 0] - goals[:, :, 1], axis=1)
    before = np.c_[np.zeros(n), lead[:, :-1]]
    sent = np.cumsum(reds, axis=1)
    sent = np.concatenate([np.zeros((n, 1, 2)), sent[:, :-1]], axis=1)
    rates = np.array([(m.gh, m.ga) for m, _ in matches])
    return goals, before, sent, rates, added


def fit(goals, before, sent, rates, rounds=60):
    pace, lead_effect, own_red, other_red = np.full(SLOTS, 1 / SLOTS), np.ones(5), 1.0, 1.0
    y = np.concatenate([goals[:, :, 0], goals[:, :, 1]])
    lam = np.r_[rates[:, 0], rates[:, 1]][:, None]
    state = np.clip(np.concatenate([before, -before]), -2, 2).astype(int) + 2
    own, other = np.concatenate([sent[:, :, 0], sent[:, :, 1]]), np.concatenate([sent[:, :, 1], sent[:, :, 0]])
    for _ in range(rounds):
        red = own_red ** np.minimum(own, 2) * other_red ** np.minimum(other, 2)
        pace = y.sum(0) / (lam * lead_effect[state] * red).sum(0)
        pace = smooth(pace)
        base = lam * pace[None] * red
        lead_effect = np.array([y[state == s].sum() / base[state == s].sum() for s in range(5)])
        lead_effect /= lead_effect[2]
        base = lam * pace[None] * lead_effect[state]
        own_red *= y[(own == 1) & (other == 0)].sum() / (base * own_red)[(own == 1) & (other == 0)].sum()
        other_red *= y[(other == 1) & (own == 0)].sum() / (base * other_red)[(other == 1) & (own == 0)].sum()
    return {'pace': pace, 'lead': lead_effect, 'own_red': own_red, 'other_red': other_red}


def smooth(pace):
    out = pace.copy()
    for start, stop in ((0, 45), (46, 91)):
        x = np.arange(stop - start)
        out[start:stop] = np.polyval(np.polyfit(x, pace[start:stop], 1), x)
    return out


def outlook(model, rates, lead, own_home, own_away, first, share=1.0):
    n = len(lead)
    state = np.zeros((n, 2 * SPAN + 1))
    state[np.arange(n), np.clip(lead, -SPAN, SPAN).astype(int) + MIDDLE] = 1
    gaps = np.arange(-SPAN, SPAN + 1)
    up = model['lead'][np.clip(gaps, -2, 2) + 2]
    down = up[::-1]
    home = rates[:, 0] * model['own_red'] ** np.minimum(own_home, 2) * model['other_red'] ** np.minimum(own_away, 2)
    away = rates[:, 1] * model['own_red'] ** np.minimum(own_away, 2) * model['other_red'] ** np.minimum(own_home, 2)
    for slot in range(first, SLOTS):
        steps = ADDED_STEPS if slot in (45, 91) else 1
        pace = model['pace'][slot] * (share if slot == first else 1.0) / steps
        a, b = home[:, None] * pace * up[None], away[:, None] * pace * down[None]
        for _ in range(steps):
            rise, fall = state * a, state * b
            rise[:, -1] = 0
            fall[:, 0] = 0
            state = state - rise - fall
            state[:, 1:] += rise[:, :-1]
            state[:, :-1] += fall[:, 1:]
    return np.c_[state[:, :MIDDLE].sum(1), state[:, MIDDLE], state[:, MIDDLE + 1:].sum(1)]


def anchored(model, rates, prior, lead, own_home, own_away, first):
    now = outlook(model, rates, lead, own_home, own_away, first)
    start = outlook(model, rates, np.zeros(len(lead)), np.zeros(len(lead)), np.zeros(len(lead)), 0)
    left = model['pace'][first:].sum() / model['pace'].sum()
    p = now * (prior / start) ** left
    return p / p.sum(1, keepdims=True)


def main():
    matches = load()
    goals, before, sent, rates, added = tensors(matches)
    season = np.array([m.season for m, _ in matches])
    prior = np.array([(m.pa, m.pd, m.ph) for m, _ in matches])
    prior /= prior.sum(1, keepdims=True)
    final = goals.sum(1)
    truth = np.sign(final[:, 0] - final[:, 1]).astype(int) + 1
    early, late = season <= LAST_FIT_SEASON, season > LAST_FIT_SEASON
    model = fit(goals[early], before[early], sent[early], rates[early])
    everything = fit(goals, before, sent, rates)
    for name, m in (('fitted to 2023-24', model), ('all seasons', everything)):
        print(f"{name}: goal rate when 2+ down, 1 down, level, 1 up, 2+ up {m['lead'].round(3)}; own red {m['own_red']:.2f}, "
              f"opponent red {m['other_red']:.2f}; share before half-time {m['pace'][:46].sum() / m['pace'].sum():.3f}")
    plain = {'pace': model['pace'], 'lead': np.ones(5), 'own_red': 1.0, 'other_red': 1.0}
    rows = np.arange(late.sum())
    lost = lambda p: -np.log(np.clip(p[rows, truth[late]], 1e-12, 1)).mean()
    print(f'Tested on {late.sum():,} matches from {LAST_FIT_SEASON + 1}-{LAST_FIT_SEASON % 100 + 2} onward')
    pooled = []
    for label, first in (('kick-off', 0), ("15'", 15), ("30'", 30), ('half-time', 46), ("60'", 61), ("75'", 76), ("85'", 86), ("90'", 91)):
        lead = before[late, first]
        a, b = sent[late, first, 0], sent[late, first, 1]
        simple = outlook(plain, rates[late], lead, a, b, first)
        better = outlook(model, rates[late], lead, a, b, first)
        best = anchored(model, rates[late], prior[late], lead, a, b, first)
        pooled.append(best)
        off = (a + b) > 0
        extra = f'  with a red card ({off.sum()}): simple {-np.log(simple[off][np.arange(off.sum()), truth[late][off]]).mean():.4f} fitted {-np.log(best[off][np.arange(off.sum()), truth[late][off]]).mean():.4f}' if off.sum() > 60 else ''
        print(f"{label:10s} simple {lost(simple):.4f}  fitted {lost(better):.4f}  anchored {lost(best):.4f}  correct {(best.argmax(1) == truth[late]).mean() * 100:.1f}%{extra}")
    p = np.vstack(pooled[1:]).ravel()
    y = np.eye(3)[np.tile(truth[late], len(pooled) - 1)].ravel()
    for low, high in ((0, .05), (.05, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, .97), (.97, 1.01)):
        inside = (p >= low) & (p < high)
        print(f'  said {p[inside].mean():.3f} happened {y[inside].mean():.3f} n={inside.sum()}')
    for slot, name in ((45, 'first'), (91, 'second')):
        extra = np.array([e for s, e in added if s == slot])
        print(f'{name} half added time: {len(extra)} goals, share still to come after k minutes', [round((extra > k).mean(), 3) for k in range(0, 13)])
    if '--save' in sys.argv:
        first, second = [[round(float((np.array([e for s, e in added if s == slot]) > k).mean()), 3) for k in range(0, 13)] for slot in (45, 91)]
        out = {'pace': [round(float(v), 6) for v in everything['pace']], 'lead': [round(float(v), 4) for v in everything['lead']],
               'own_red': round(everything['own_red'], 4), 'other_red': round(everything['other_red'], 4), 'added_left': [first, second]}
        with open(os.path.join(ROOT, 'live_model.json'), 'w') as handle:
            json.dump(out, handle, indent=1)
        print('Saved live_model.json')


if __name__ == '__main__':
    main()
