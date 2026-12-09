import numpy as np
import pandas as pd
from math import lgamma

K_DOMESTIC = 12
K_EUROPE = 30
K_LEAGUE = 12
HOME_DOMESTIC = 80
HOME_EUROPE = 60
PROMOTED_GAP = 80
UNRATED_LEAGUE_LEVEL = -150
MARGIN_MULTIPLIER = 0.35
MAX_GOALS = 10
LEAGUE_PHASE_ROUNDS = 8
LEAGUE_PHASE_TEAMS = 36
FORMAT_SINCE = 2024

UEFA_NAMES = {
    'AEK Athens': 'AEK', 'Athletic Club': 'Ath Bilbao', 'Atleti': 'Ath Madrid', 'Atlético': 'Ath Madrid',
    'Atlético de Madrid': 'Ath Madrid', 'Atlético Madrid': 'Ath Madrid', 'Bayern': 'Bayern Munich',
    'Bayern München': 'Bayern Munich', 'B. Dortmund': 'Dortmund', 'Borussia Dortmund': 'Dortmund',
    'Basaksehir': 'Buyuksehyr', 'Istanbul Basaksehir': 'Buyuksehyr', 'LOSC': 'Lille', 'Legia Warszawa': 'Legia',
    'N.E.C.': 'Nijmegen', 'PSV': 'PSV Eindhoven', 'Rapid Wien': 'SK Rapid', 'Sturm': 'Sturm Graz',
    'Sporting CP': 'Sp Lisbon', 'Union SG': 'St. Gilloise', 'Vitória SC': 'Guimaraes', 'KuPS Kuopio': 'KuPS',
    'Paris': 'Paris SG', 'Paris Saint-Germain': 'Paris SG', 'Internazionale': 'Inter', 'Lech': 'Lech Poznan',
    'Manchester City': 'Man City', 'Man. City': 'Man City', 'Manchester United': 'Man United',
    'Man. United': 'Man United', 'Man Utd': 'Man United', 'Tottenham Hotspur': 'Tottenham',
    'CSKA Moskva': 'CSKA Moscow', 'Spartak Moskva': 'Spartak Moscow', 'Lokomotiv Moskva': 'Lokomotiv Moscow',
    'Wolfsberg': 'Wolfsberger AC', 'Standard Liège': 'Standard', 'Schalke': 'Schalke 04',
    'Mönchengladbach': "M'gladbach", 'St-Étienne': 'St Etienne', 'Espanyol': 'Espanol', 'Frankfurt': 'Ein Frankfurt',
    'Braga': 'Sp Braga', 'Olympiacos': 'Olympiakos', 'Rayo Vallecano': 'Vallecano', 'Sint-Truidense': 'St Truiden',
    'Malmö': 'Malmo FF', 'Lausanne-Sport': 'Lausanne', 'Copenhagen': 'FC Copenhagen', 'FC Porto': 'Porto',
    'Leipzig': 'RB Leipzig', 'Real Betis': 'Betis', 'Real Sociedad': 'Sociedad', 'Bodø/Glimt': 'Bodo/Glimt',
    'Brøndby': 'Brondby', 'Lillestrøm': 'Lillestrom', 'Nordsjælland': 'Nordsjaelland', 'Djurgården': 'Djurgarden',
    'Fenerbahçe': 'Fenerbahce', 'Häcken': 'Hacken', 'Mjällby': 'Mjallby', 'Raków': 'Rakow', 'U. Craiova': 'U Craiova',
    'Zürich': 'Zurich', 'Omonoia': 'Omonia', 'Crvena zvezda': 'Crvena Zvezda', 'GNK Dinamo': 'Dinamo Zagreb',
    'Shakhtar': 'Shakhtar Donetsk', 'M. Haifa': 'Maccabi Haifa', 'Plzen': 'Viktoria Plzen', 'CSKA-Sofia': 'CSKA Sofia',
    'S. Bratislava': 'Slovan Bratislava', 'H. Beer-Sheva': 'Hapoel Beer-Sheva', 'L. Red Imps': 'Lincoln Red Imps',
    'M. Tel-Aviv': 'Maccabi Tel-Aviv',
}


def rating_name(name):
    return UEFA_NAMES.get(name, name)


def neutral_flags(matches):
    matches = matches.reset_index(drop=True)
    flags = np.zeros(len(matches), dtype=bool)
    sizes = matches.groupby(['competition', 'season'])['round'].transform('size')
    last = matches.groupby(['competition', 'season'])['round'].transform('max')
    flags |= ((matches['round'] == last) & (sizes > 100) & (matches['round'] > LEAGUE_PHASE_ROUNDS)).values
    venues = matches.groupby(['season', 'home'])['location'].agg(lambda s: s.mode().iloc[0] if len(s) >= 2 else None)
    for i, (season, home, location) in enumerate(zip(matches['season'], matches['home'], matches['location'])):
        venue = venues.get((season, home))
        if venue is not None and location != venue:
            flags[i] = True
    return flags


def _result(hg, ag):
    return 1.0 if hg > ag else 0.5 if hg == ag else 0.0


def _expected(diff):
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def compute_ratings(domestic, matches, until=None):
    europe = matches.assign(neutral=neutral_flags(matches)).dropna(subset=['hg', 'ag'])
    if until is not None:
        europe = europe[europe['kickoff_utc'] < until]
        domestic = domestic[domestic['date'] < until[:10]]
    events = pd.concat([
        pd.DataFrame({'date': domestic['date'].astype(str), 'kind': 0, 'league': domestic['league'],
                      'home': domestic['home'], 'away': domestic['away'], 'hg': domestic['hg'], 'ag': domestic['ag'],
                      'neutral': False, 'row': -1}),
        pd.DataFrame({'date': europe['kickoff_utc'].str[:10], 'kind': 1, 'league': '',
                      'home': europe['home'].map(rating_name), 'away': europe['away'].map(rating_name),
                      'hg': europe['hg'], 'ag': europe['ag'], 'neutral': europe['neutral'], 'row': europe.index}),
    ]).sort_values(['date', 'kind'], kind='mergesort')
    dev, league_of, level, seen = {}, {}, {}, {}
    pre_match = {}
    for date, kind, league, home, away, hg, ag, neutral, row in events.itertuples(index=False):
        date = pd.Timestamp(date)
        if kind == 0:
            for club in (home, away):
                if club not in dev or league_of.get(club) != league:
                    members = [dev[c] for c, lg in league_of.items() if lg == league and c != club and (date - seen[c]).days < 400]
                    dev[club] = (np.mean(members) - PROMOTED_GAP) if members else 0.0
                    league_of[club] = league
                    level.setdefault(league, 0.0)
                seen[club] = date
            change = K_DOMESTIC * (1 + MARGIN_MULTIPLIER * np.log1p(abs(hg - ag))) * (
                _result(hg, ag) - _expected(dev[home] + HOME_DOMESTIC - dev[away]))
            dev[home] += change
            dev[away] -= change
            continue
        for club in (home, away):
            if club not in dev:
                dev[club], league_of[club], seen[club] = 0.0, None, date
        strength = [dev[c] + (level[league_of[c]] if league_of[c] else UNRATED_LEAGUE_LEVEL) for c in (home, away)]
        pre_match[row] = strength[0] - strength[1]
        scale = 1 + MARGIN_MULTIPLIER * np.log1p(abs(hg - ag))
        surprise = _result(hg, ag) - _expected(strength[0] - strength[1] + (0 if neutral else HOME_EUROPE))
        dev[home] += K_EUROPE * scale * surprise
        dev[away] -= K_EUROPE * scale * surprise
        for club, sign in ((home, 1), (away, -1)):
            if league_of[club]:
                level[league_of[club]] += sign * K_LEAGUE * scale * surprise
    ratings = {c: dev[c] + (level[league_of[c]] if league_of[c] else UNRATED_LEAGUE_LEVEL) for c in dev}
    history = europe.assign(diff=europe.index.map(pre_match))
    return ratings, history


def fit_goal_model(history, iterations=50):
    diff = history['diff'].to_numpy(dtype=float) / 400.0
    home = (~history['neutral'].to_numpy(dtype=bool)).astype(float)
    goals = np.r_[history['hg'].to_numpy(dtype=float), history['ag'].to_numpy(dtype=float)]
    design = np.c_[np.ones(2 * len(diff)), np.r_[home, -home], np.r_[diff, -diff]]
    theta = np.array([np.log(goals.mean()), 0.0, 0.0])
    for _ in range(iterations):
        rate = np.exp(design @ theta)
        step = np.linalg.solve(design.T @ (design * rate[:, None]), design.T @ (goals - rate))
        theta = theta + step
        if np.abs(step).max() < 1e-10:
            break
    return tuple(float(v) for v in theta)


def goal_rates(params, diff, neutral):
    base, edge, slope = params
    d = np.asarray(diff, dtype=float) / 400.0
    home = 1.0 - np.asarray(neutral, dtype=float)
    return np.exp(base + edge * home + slope * d), np.exp(base - edge * home - slope * d)


def outcome_probabilities(params, diff, neutral):
    lh, la = goal_rates(params, diff, neutral)
    goals = np.arange(MAX_GOALS + 1)
    log_factorial = np.array([lgamma(g + 1.0) for g in goals])
    ph = np.exp(goals[None, :] * np.log(np.atleast_1d(lh)[:, None]) - np.atleast_1d(lh)[:, None] - log_factorial[None, :])
    pa = np.exp(goals[None, :] * np.log(np.atleast_1d(la)[:, None]) - np.atleast_1d(la)[:, None] - log_factorial[None, :])
    joint = ph[:, :, None] * pa[:, None, :]
    lower = np.tril(np.ones((MAX_GOALS + 1, MAX_GOALS + 1)), -1)
    home_win = (joint * lower[None]).sum((1, 2))
    away_win = (joint * lower.T[None]).sum((1, 2))
    draw = joint.sum((1, 2)) - home_win - away_win
    probs = np.c_[away_win, draw, home_win]
    return probs / probs.sum(1, keepdims=True)


def league_phase_table(matches, teams):
    matches = matches.dropna(subset=['hg', 'ag'])
    index = {team: i for i, team in enumerate(teams)}
    n = len(teams)
    home = np.array([index[t] for t in matches['home']], dtype=int)
    away = np.array([index[t] for t in matches['away']], dtype=int)
    hg = matches['hg'].to_numpy(dtype=float)
    ag = matches['ag'].to_numpy(dtype=float)
    keys = table_keys(home, away, hg[None, :], ag[None, :], n, _opponent_matrix(home, away, n))[0]
    rng = np.random.default_rng(0)
    order = rank_order(keys[None], rng)[0]
    frame = pd.DataFrame(keys[order][:, :3].astype(int), columns=['points', 'goal_diff', 'goals_for'])
    frame.insert(0, 'team', [teams[i] for i in order])
    frame.insert(1, 'played', [int(((home == i) | (away == i)).sum()) for i in order])
    return frame


def _opponent_matrix(home, away, n):
    matrix = np.zeros((n, n))
    np.add.at(matrix, (home, away), 1)
    np.add.at(matrix, (away, home), 1)
    return matrix


def table_keys(home, away, hg, ag, n, opponents):
    sims = hg.shape[0]
    keys = np.zeros((sims, n, 9))
    rows = np.arange(sims)[:, None]
    home_points = np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
    away_points = np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
    for column, home_value, away_value in ((0, home_points, away_points), (1, hg - ag, ag - hg), (2, hg, ag),
                                            (3, np.zeros_like(hg), ag), (4, (hg > ag) * 1.0, (ag > hg) * 1.0),
                                            (5, np.zeros_like(hg), (ag > hg) * 1.0)):
        np.add.at(keys[:, :, column], (rows, home[None, :].repeat(sims, 0)), home_value)
        np.add.at(keys[:, :, column], (rows, away[None, :].repeat(sims, 0)), away_value)
    keys[:, :, 6:9] = np.einsum('ij,sjk->sik', opponents, keys[:, :, 0:3])
    return keys


def rank_order(keys, rng):
    sims, n, _ = keys.shape
    lots = rng.random((sims, n))
    orders = np.empty((sims, n), dtype=int)
    for s in range(sims):
        columns = [lots[s]] + [-keys[s, :, c] for c in range(keys.shape[2] - 1, -1, -1)]
        orders[s] = np.lexsort(columns)
    return orders


STAGES = {9: 'playoff', 10: 'playoff', 11: 'round16', 12: 'round16', 13: 'quarter', 14: 'quarter',
          15: 'semi', 16: 'semi', 17: 'final'}
PLAYOFF_PAIRINGS = [((9, 10), (23, 24)), ((11, 12), (21, 22)), ((13, 14), (19, 20)), ((15, 16), (17, 18))]
ROUND16_SECTIONS = [((1, 2), 3), ((3, 4), 2), ((5, 6), 1), ((7, 8), 0)]
EXTRA_TIME_SHARE = 1.0 / 3.0
OUTCOMES = ['top8', 'playoff', 'eliminated', 'round16', 'quarter', 'semi', 'final', 'winner']


class Rates:
    def __init__(self, ratings, params, names):
        self.params = params
        self.strength = {team: ratings.get(rating_name(team), UNRATED_LEAGUE_LEVEL) for team in names}
        self.cache = {}

    def __call__(self, home, away, neutral=False):
        key = (home, away, neutral)
        if key not in self.cache:
            lh, la = goal_rates(self.params, [self.strength[home] - self.strength[away]], [neutral])
            self.cache[key] = (float(lh[0]), float(la[0]))
        return self.cache[key]


def knockout_ties(matches, teams):
    known = set(teams)
    ties = {}
    for row in matches.itertuples(index=False):
        stage = STAGES.get(int(row.round))
        if stage is None or row.home not in known or row.away not in known:
            continue
        ties.setdefault(stage, {}).setdefault(frozenset((row.home, row.away)), []).append(row)
    return ties


def _play_tie(first, second, legs, rates, rng, single=False):
    goals = {first: 0, second: 0}
    played = {(leg.home, leg.away): leg for leg in legs}
    order = [(second, first)] if single else [(first, second), (second, first)]
    last_home = order[-1][0]
    for home, away in order:
        leg = played.get((home, away))
        if leg is not None and pd.notna(leg.hg):
            goals[home] += int(leg.hg)
            goals[away] += int(leg.ag)
            continue
        lh, la = rates(home, away, single)
        goals[home] += rng.poisson(lh)
        goals[away] += rng.poisson(la)
    if goals[first] != goals[second]:
        return first if goals[first] > goals[second] else second
    leg = played.get(order[-1])
    if leg is not None and pd.notna(leg.hg):
        return None
    away_team = second if last_home == first else first
    lh, la = rates(last_home, away_team, single)
    extra_home = rng.poisson(lh * EXTRA_TIME_SHARE)
    extra_away = rng.poisson(la * EXTRA_TIME_SHARE)
    if extra_home != extra_away:
        return last_home if extra_home > extra_away else away_team
    return last_home if rng.random() < 0.5 else away_team


def _known_winner(legs, pair):
    finished = [leg for leg in legs if pd.notna(leg.hg)]
    expected = 1 if len(legs) == 1 else 2
    if len(finished) < expected:
        return None
    goals = {team: 0 for team in pair}
    for leg in finished:
        goals[leg.home] += int(leg.hg)
        goals[leg.away] += int(leg.ag)
    a, b = tuple(pair)
    if goals[a] != goals[b]:
        return a if goals[a] > goals[b] else b
    decider = max(finished, key=lambda leg: leg.kickoff_utc)
    named = getattr(decider, 'winner', None)
    return named if named in pair else None


def _resolve(pair, ties, stage, position, rates, rng, next_round):
    a, b = sorted(pair, key=lambda t: position[t])
    legs = ties.get(stage, {}).get(frozenset(pair), [])
    single = stage == 'final'
    winner = _known_winner(legs, pair) if legs else None
    if winner is None:
        winner = _play_tie(b, a, legs, rates, rng, single)
    if winner is None:
        winner = next_round.get(frozenset(pair))
    if winner is None:
        winner = a if rng.random() < 0.5 else b
    return winner


def _pairs_from_feed(ties, stage):
    return [tuple(pair) for pair in ties.get(stage, {})]


def _choose(first, second, published, rng):
    for option in (first, second):
        if any(frozenset(pair) in published for pair in option):
            return option
    return first if rng.random() < 0.5 else second


def simulate_knockout(order, teams, ties, rates, rng, advanced):
    position = {teams[i]: rank + 1 for rank, i in enumerate(order)}
    at = {rank + 1: teams[i] for rank, i in enumerate(order)}
    feed_winners = {}
    later = {'playoff': 'round16', 'round16': 'quarter', 'quarter': 'semi', 'semi': 'final'}
    for stage, nxt in later.items():
        for pair in ties.get(stage, {}):
            for future in ties.get(nxt, {}):
                common = pair & future
                if len(common) == 1:
                    feed_winners[pair] = next(iter(common))
    pairs = _pairs_from_feed(ties, 'playoff')
    if len(pairs) != 8:
        pairs = []
        published = set(ties.get('playoff', {}))
        for seeded, unseeded in PLAYOFF_PAIRINGS:
            a, b = at[seeded[0]], at[seeded[1]]
            x, y = at[unseeded[0]], at[unseeded[1]]
            pairs.extend(_choose([(a, x), (b, y)], [(a, y), (b, x)], published, rng))
    playoff_winner = {}
    for pair in pairs:
        winner = _resolve(pair, ties, 'playoff', position, rates, rng, feed_winners)
        seed = min(position[t] for t in pair)
        playoff_winner[seed] = winner
    pairs = _pairs_from_feed(ties, 'round16')
    if len(pairs) != 8:
        pairs = []
        published = set(ties.get('round16', {}))
        for seeds, pairing in ROUND16_SECTIONS:
            source = PLAYOFF_PAIRINGS[pairing][0]
            x, y = playoff_winner[source[0]], playoff_winner[source[1]]
            a, b = at[seeds[0]], at[seeds[1]]
            pairs.extend(_choose([(a, x), (b, y)], [(a, y), (b, x)], published, rng))
    section = {}
    for pair in pairs:
        seed = min(position[t] for t in pair)
        for team in pair:
            section[team] = 'AD' if seed in (1, 2, 7, 8) else 'BC'
            advanced[team].add('round16')
    winners = [_resolve(pair, ties, 'round16', position, rates, rng, feed_winners) for pair in pairs]
    group = {team: (min(position[t] for t in pair) + 1) // 2 for pair, team in zip(pairs, winners)}
    pairs = _pairs_from_feed(ties, 'quarter')
    if len(pairs) != 4:
        sections = {key: [t for t in winners if group[t] == key] for key in (1, 2, 3, 4)}
        pairs = []
        published = set(ties.get('quarter', {}))
        for left, right in ((1, 4), (2, 3)):
            (a, b), (x, y) = sections[left], sections[right]
            pairs.extend(_choose([(a, x), (b, y)], [(a, y), (b, x)], published, rng))
    for pair in pairs:
        for team in pair:
            advanced[team].add('quarter')
    winners = [_resolve(pair, ties, 'quarter', position, rates, rng, feed_winners) for pair in pairs]
    pairs = _pairs_from_feed(ties, 'semi')
    if len(pairs) != 2:
        a, b = [t for t in winners if section[t] == 'AD']
        x, y = [t for t in winners if section[t] == 'BC']
        pairs = _choose([(a, x), (b, y)], [(a, y), (b, x)], set(ties.get('semi', {})), rng)
    for pair in pairs:
        for team in pair:
            advanced[team].add('semi')
    winners = [_resolve(pair, ties, 'semi', position, rates, rng, feed_winners) for pair in pairs]
    for team in winners:
        advanced[team].add('final')
    champion = _resolve(tuple(winners), ties, 'final', position, rates, rng, feed_winners)
    advanced[champion].add('winner')


def simulate_competition(matches, ratings, params, n_sims, seed=42):
    league = matches[matches['round'] <= LEAGUE_PHASE_ROUNDS]
    teams = sorted(set(league['home']) | set(league['away']))
    n = len(teams)
    index = {team: i for i, team in enumerate(teams)}
    home = np.array([index[t] for t in league['home']], dtype=int)
    away = np.array([index[t] for t in league['away']], dtype=int)
    rng = np.random.default_rng(seed)
    rates = Rates(ratings, params, teams)
    played = league['hg'].notna().to_numpy()
    hg = np.tile(league['hg'].fillna(0).to_numpy(dtype=float), (n_sims, 1))
    ag = np.tile(league['ag'].fillna(0).to_numpy(dtype=float), (n_sims, 1))
    for j in np.flatnonzero(~played):
        lh, la = rates(league['home'].iloc[j], league['away'].iloc[j])
        hg[:, j] = rng.poisson(lh, n_sims)
        ag[:, j] = rng.poisson(la, n_sims)
    keys = table_keys(home, away, hg, ag, n, _opponent_matrix(home, away, n))
    orders = rank_order(keys, rng)
    ties = knockout_ties(matches, teams)
    positions = np.zeros((n, n))
    counts = {team: dict.fromkeys(OUTCOMES, 0) for team in teams}
    points = np.zeros((n_sims, n))
    for s in range(n_sims):
        order = orders[s]
        positions[order, np.arange(n)] += 1
        points[s] = keys[s, :, 0]
        advanced = {team: set() for team in teams}
        for rank, i in enumerate(order):
            team = teams[i]
            advanced[team].add('top8' if rank < 8 else 'playoff' if rank < 24 else 'eliminated')
        simulate_knockout(order, teams, ties, rates, rng, advanced)
        for team, reached in advanced.items():
            for outcome in reached:
                counts[team][outcome] += 1
    result = pd.DataFrame([{**{'team': team}, **{k: v / n_sims for k, v in counts[team].items()}} for team in teams])
    result['round16'] = result['round16'].clip(lower=result['top8'])
    result['expected_points'] = points.mean(0)
    result['points_p10'] = np.percentile(points, 10, axis=0)
    result['points_p90'] = np.percentile(points, 90, axis=0)
    result['position_probabilities'] = [list(positions[i] / n_sims) for i in range(n)]
    result['strength'] = [rates.strength[t] for t in teams]
    return result
