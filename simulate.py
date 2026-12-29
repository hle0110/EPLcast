import numpy as np
import pandas as pd
from features import (BASE_ELO, ELO_K, HOME_ADVANTAGE, ELO_MARGIN_MULTIPLIER, FORM_WINDOW,
                      FEATURE_COLUMNS, TIER_ADJUSTMENT, TOP_DIVISION, STRENGTH_RATE, team_prev_tier_map, promoted_to_top,
                      goal_strengths, expected_goals, strength_errors, performance)
from leagues import LEAGUE

LEAGUE_AVG_GOALS = 1.35
LEAGUE_AVG_SOT = 4.5
LONG_WINDOW = 10
SCORELINE_TRIES = 12
SIMULATED_XG = {'on_target': 0.171, 'goal': 0.201, 'home': 0.092, 'base': 0.324}
FORM_KEYS = ['points', 'gf', 'ga', 'sot_for', 'sot_against']
FORM_DEFAULTS = {'points': 1.35, 'gf': LEAGUE_AVG_GOALS, 'ga': LEAGUE_AVG_GOALS,
                 'sot_for': LEAGUE_AVG_SOT, 'sot_against': LEAGUE_AVG_SOT}
TABLE_KEYS = ['Points', 'Wins', 'Draws', 'Losses', 'GoalsFor', 'GoalsAgainst']
HEAD_TO_HEAD_KEYS = ['MutualPoints', 'MutualGoalDiff', 'MutualPlayed']
AWAY_KEYS = ['MutualAwayGoals', 'MutualAwayWins']
LADDERS = {'germany': ['goal_diff', 'goals_for', 'mutual_goal_diff', 'mutual_away_goals', 'away_goals'],
           'france': ['goal_diff', 'mutual_points', 'mutual_goal_diff', 'goals_for', 'wins', 'away_wins']}
LOT_SEED = 7
SAFETY_PLACE = 17
OUTCOME_ORDER = ['away team win', 'draw', 'home team win']


def round_robin_schedule(teams, rng):
    teams = list(teams)
    rng.shuffle(teams)
    n = len(teams)
    if n % 2 == 1:
        teams.append(None)
        n += 1
    rounds = []
    arr = teams[:]
    for _ in range(n - 1):
        pairs = []
        for i in range(n // 2):
            t1, t2 = arr[i], arr[n - 1 - i]
            if t1 is not None and t2 is not None:
                pairs.append((t1, t2))
        rounds.append(pairs)
        arr.insert(1, arr.pop())
    second_leg = [[(b, a) for (a, b) in rnd] for rnd in rounds]
    return rounds + second_leg


def remaining_fixtures(season_matches, teams):
    played = set(zip(season_matches['home_team_name'], season_matches['away_team_name']))
    fixtures = []
    for home in teams:
        for away in teams:
            if home != away and (home, away) not in played:
                fixtures.append((home, away))
    return fixtures


def group_into_rounds(fixtures, rng):
    remaining = list(fixtures)
    rng.shuffle(remaining)
    rounds = []
    while remaining:
        used = set()
        current = []
        leftover = []
        for home, away in remaining:
            if home in used or away in used:
                leftover.append((home, away))
                continue
            current.append((home, away))
            used.add(home)
            used.add(away)
        rounds.append(current)
        remaining = leftover
    return rounds


def rounds_in_order(fixtures):
    rounds = []
    current = []
    used = set()
    for home, away in fixtures:
        if home in used or away in used:
            rounds.append(current)
            current = []
            used = set()
        current.append((home, away))
        used.add(home)
        used.add(away)
    if current:
        rounds.append(current)
    return rounds


def ordered_remaining_fixtures(season_matches, teams, schedule):
    remaining = set(remaining_fixtures(season_matches, teams))
    ordered = []
    if schedule is not None:
        for row in schedule.sort_values(['kickoff_utc', 'home_team_name'], kind='mergesort').itertuples():
            pair = (row.home_team_name, row.away_team_name)
            if pair in remaining:
                ordered.append(pair)
                remaining.discard(pair)
    return ordered, sorted(remaining)


def empty_table(teams):
    return {t: {'Points': 0, 'Wins': 0, 'Draws': 0, 'Losses': 0, 'GoalsFor': 0, 'GoalsAgainst': 0, 'Played': 0} for t in teams}


def _apply_result(table, home, away, hg, ag):
    if hg > ag:
        table[home]['Points'] += 3
        table[home]['Wins'] += 1
        table[away]['Losses'] += 1
    elif ag > hg:
        table[away]['Points'] += 3
        table[away]['Wins'] += 1
        table[home]['Losses'] += 1
    else:
        table[home]['Points'] += 1
        table[away]['Points'] += 1
        table[home]['Draws'] += 1
        table[away]['Draws'] += 1
    table[home]['GoalsFor'] += hg
    table[home]['GoalsAgainst'] += ag
    table[away]['GoalsFor'] += ag
    table[away]['GoalsAgainst'] += hg
    table[home]['Played'] += 1
    table[away]['Played'] += 1


def table_from_results(season_matches, teams):
    table = empty_table(teams)
    for row in season_matches.itertuples():
        home, away = row.home_team_name, row.away_team_name
        if home not in table or away not in table:
            continue
        _apply_result(table, home, away, int(row.home_team_score), int(row.away_team_score))
    return table


def head_to_head_from_results(season_matches, teams):
    index = {team: i for i, team in enumerate(teams)}
    mutual = {key: np.zeros((len(teams), len(teams)), dtype=int) for key in HEAD_TO_HEAD_KEYS + AWAY_KEYS}
    for row in season_matches.itertuples():
        if row.home_team_name not in index or row.away_team_name not in index:
            continue
        h, a = index[row.home_team_name], index[row.away_team_name]
        hg, ag = int(row.home_team_score), int(row.away_team_score)
        mutual['MutualPoints'][h, a] += 3 if hg > ag else (1 if hg == ag else 0)
        mutual['MutualPoints'][a, h] += 3 if ag > hg else (1 if hg == ag else 0)
        mutual['MutualGoalDiff'][h, a] += hg - ag
        mutual['MutualGoalDiff'][a, h] += ag - hg
        mutual['MutualPlayed'][h, a] += 1
        mutual['MutualPlayed'][a, h] += 1
        mutual['MutualAwayGoals'][a, h] += ag
        mutual['MutualAwayWins'][a, h] += ag > hg
    return mutual


def last_played_tier(history):
    ordered = history.sort_values('match_date', kind='mergesort')
    tiers = {}
    for row in ordered.itertuples():
        tiers[row.home_team_name] = row.tier
        tiers[row.away_team_name] = row.tier
    return tiers


def _team_history(history, team):
    played = history[(history['home_team_name'] == team) | (history['away_team_name'] == team)]
    played = played.sort_values('match_date', kind='mergesort')
    at_home = (played['home_team_name'] == team).values
    gf = np.where(at_home, played['home_team_score'], played['away_team_score']).astype(float)
    ga = np.where(at_home, played['away_team_score'], played['home_team_score']).astype(float)
    sot_for = np.where(at_home, played['home_shots_on_target'], played['away_shots_on_target']).astype(float)
    sot_against = np.where(at_home, played['away_shots_on_target'], played['home_shots_on_target']).astype(float)
    points = np.where(gf > ga, 3.0, np.where(gf == ga, 1.0, 0.0))
    return {'points': points, 'gf': gf, 'ga': ga, 'sot_for': sot_for, 'sot_against': sot_against}


def _long_mean(values, default):
    tail = values[-LONG_WINDOW:]
    return float(tail.mean()) if len(tail) else default


def init_state(history, elo_ratings, teams, n_simulations, target_tier=1, window=FORM_WINDOW):
    tiers = last_played_tier(history)
    n_teams = len(teams)
    base = {key: np.zeros(n_teams) for key in ['elo', 'attack', 'defense', 'sot_attack', 'sot_defense',
                                               'goal_attack', 'goal_defence']}
    _, goal_attack, goal_defence = goal_strengths(history.sort_values(['match_date', 'tier', 'match_id'], kind='mergesort'))
    buffers = {key: np.zeros((n_teams, window)) for key in FORM_KEYS}
    counts = np.zeros(n_teams, dtype=int)
    for i, team in enumerate(teams):
        past = _team_history(history, team)
        base['attack'][i] = _long_mean(past['gf'], LEAGUE_AVG_GOALS)
        base['defense'][i] = _long_mean(past['ga'], LEAGUE_AVG_GOALS)
        base['sot_attack'][i] = _long_mean(past['sot_for'], LEAGUE_AVG_SOT)
        base['sot_defense'][i] = _long_mean(past['sot_against'], LEAGUE_AVG_SOT)
        recent = min(len(past['gf']), window)
        counts[i] = recent
        if recent:
            for key in FORM_KEYS:
                buffers[key][i, :recent] = past[key][-recent:]
        rating = elo_ratings.get(team, BASE_ELO)
        rating -= (tiers.get(team, target_tier) - target_tier) * TIER_ADJUSTMENT
        base['elo'][i] = rating
        base['goal_attack'][i] = goal_attack.get(team, 0.0)
        base['goal_defence'][i] = goal_defence.get(team, 0.0)
    state = {key: np.tile(values, (n_simulations, 1)) for key, values in base.items()}
    state['buffers'] = {key: np.tile(values, (n_simulations, 1, 1)) for key, values in buffers.items()}
    state['counts'] = np.tile(counts, (n_simulations, 1))
    return state


def _form_means(state):
    counts = state['counts']
    means = {}
    for key in FORM_KEYS:
        totals = state['buffers'][key].sum(axis=2)
        means[key] = np.where(counts > 0, totals / np.maximum(counts, 1), FORM_DEFAULTS[key])
    return means


def _push_form(state, sims, teams, values):
    window = state['buffers']['points'].shape[2]
    counts = state['counts'][sims, teams]
    full = counts >= window
    for key in FORM_KEYS:
        rows = state['buffers'][key][sims, teams]
        shifted = np.concatenate([rows[:, 1:], values[key][:, None]], axis=1)
        rows = np.where(full[:, None], shifted, rows)
        open_slots = ~full
        rows[open_slots, counts[open_slots]] = values[key][open_slots]
        state['buffers'][key][sims, teams] = rows
    state['counts'][sims, teams] = np.minimum(counts + 1, window)


def fixture_features(state, sims, home, away, prev_tier):
    form = _form_means(state)
    strength_home, strength_away = expected_goals(state['goal_attack'][sims, home], state['goal_defence'][sims, home],
                                                  state['goal_attack'][sims, away], state['goal_defence'][sims, away])
    columns = {
        'home_goal_strength': np.log(strength_home),
        'away_goal_strength': np.log(strength_away),
        'elo_diff': state['elo'][sims, home] - state['elo'][sims, away],
        'home_form_points': form['points'][sims, home],
        'away_form_points': form['points'][sims, away],
        'home_form_gf': form['gf'][sims, home],
        'home_form_ga': form['ga'][sims, home],
        'away_form_gf': form['gf'][sims, away],
        'away_form_ga': form['ga'][sims, away],
        'home_form_sot_for': form['sot_for'][sims, home],
        'home_form_sot_against': form['sot_against'][sims, home],
        'away_form_sot_for': form['sot_for'][sims, away],
        'away_form_sot_against': form['sot_against'][sims, away],
        'home_prev_tier': prev_tier[home],
        'away_prev_tier': prev_tier[away],
        'home_promoted_top': promoted_to_top(1, prev_tier[home]),
        'away_promoted_top': promoted_to_top(1, prev_tier[away]),
    }
    return pd.DataFrame({name: columns[name] for name in FEATURE_COLUMNS})


def sample_scorelines(rng, outcome, lam_home, lam_away, tries=SCORELINE_TRIES):
    n = len(outcome)
    home_goals = np.zeros(n, dtype=int)
    away_goals = np.zeros(n, dtype=int)
    done = np.zeros(n, dtype=bool)
    for _ in range(tries):
        hg = rng.poisson(lam_home)
        ag = rng.poisson(lam_away)
        drawn = np.where(hg > ag, 2, np.where(hg < ag, 0, 1))
        accept = ~done & (drawn == outcome)
        home_goals[accept] = hg[accept]
        away_goals[accept] = ag[accept]
        done |= accept
        if done.all():
            return home_goals, away_goals
    left = ~done
    target = outcome[left]
    winner_home = np.maximum(1, rng.poisson(lam_home[left]))
    winner_away = np.maximum(1, rng.poisson(lam_away[left]))
    margin = 1 + rng.poisson(0.5, size=left.sum())
    level = rng.poisson((lam_home[left] + lam_away[left]) / 2.0)
    home_goals[left] = np.where(target == 2, winner_home, np.where(target == 0, np.maximum(0, winner_away - margin), level))
    away_goals[left] = np.where(target == 2, np.maximum(0, winner_home - margin), np.where(target == 0, winner_away, level))
    return home_goals, away_goals


def simulated_xg(goals, on_target, at_home):
    return (SIMULATED_XG['on_target'] * on_target + SIMULATED_XG['goal'] * goals + SIMULATED_XG['home'] * at_home
            + SIMULATED_XG['base'])


def _update_ratings(state, sims, home, away, hg, ag, home_sot, away_sot, home_xg, away_xg):
    rh = state['elo'][sims, home]
    ra = state['elo'][sims, away]
    expected = 1.0 / (1.0 + 10.0 ** (-((rh + HOME_ADVANTAGE) - ra) / 400.0))
    actual = np.where(hg > ag, 1.0, np.where(hg < ag, 0.0, 0.5))
    delta = ELO_K * (1.0 + ELO_MARGIN_MULTIPLIER * np.log1p(np.abs(hg - ag))) * (actual - expected)
    state['elo'][sims, home] = rh + delta
    state['elo'][sims, away] = ra - delta
    expected_home, expected_away = expected_goals(state['goal_attack'][sims, home], state['goal_defence'][sims, home],
                                                  state['goal_attack'][sims, away], state['goal_defence'][sims, away])
    error_home, error_away = strength_errors(performance(hg, home_xg), performance(ag, away_xg), expected_home, expected_away)
    state['goal_attack'][sims, home] += STRENGTH_RATE * error_home
    state['goal_defence'][sims, away] -= STRENGTH_RATE * error_home
    state['goal_attack'][sims, away] += STRENGTH_RATE * error_away
    state['goal_defence'][sims, home] -= STRENGTH_RATE * error_away
    for key, low, high, home_value, away_value in [
        ('attack', 0.15, 5.0, hg, ag), ('defense', 0.15, 5.0, ag, hg),
        ('sot_attack', 0.5, 15.0, home_sot, away_sot), ('sot_defense', 0.5, 15.0, away_sot, home_sot),
    ]:
        state[key][sims, home] = np.clip(0.85 * state[key][sims, home] + 0.15 * home_value, low, high)
        state[key][sims, away] = np.clip(0.85 * state[key][sims, away] + 0.15 * away_value, low, high)


def _record(table, sims, home, away, hg, ag):
    home_points = np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
    away_points = np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
    table['Points'][sims, home] += home_points
    table['Points'][sims, away] += away_points
    table['Wins'][sims, home] += hg > ag
    table['Wins'][sims, away] += ag > hg
    table['Draws'][sims, home] += hg == ag
    table['Draws'][sims, away] += hg == ag
    table['Losses'][sims, home] += hg < ag
    table['Losses'][sims, away] += ag < hg
    table['GoalsFor'][sims, home] += hg
    table['GoalsAgainst'][sims, home] += ag
    table['GoalsFor'][sims, away] += ag
    table['GoalsAgainst'][sims, away] += hg
    if 'MutualPoints' in table:
        table['MutualPoints'][sims, home, away] += home_points
        table['MutualPoints'][sims, away, home] += away_points
        table['MutualGoalDiff'][sims, home, away] += hg - ag
        table['MutualGoalDiff'][sims, away, home] += ag - hg
        table['MutualPlayed'][sims, home, away] += 1
        table['MutualPlayed'][sims, away, home] += 1
    if 'MutualAwayGoals' in table:
        table['MutualAwayGoals'][sims, away, home] += ag
        table['MutualAwayWins'][sims, away, home] += ag > hg
    return home_points, away_points


def play_rounds(model, home_slots, away_slots, state, prev_tier, table, rng, fixture_slots=None, outcomes=None):
    classes = list(model.classes_)
    order = [classes.index(outcome) for outcome in OUTCOME_ORDER]
    for r in range(home_slots.shape[1]):
        valid = home_slots[:, r, :] >= 0
        sims = np.nonzero(valid)[0]
        if len(sims) == 0:
            continue
        home = home_slots[:, r, :][valid]
        away = away_slots[:, r, :][valid]
        if outcomes is not None:
            fixture_ids = fixture_slots[:, r, :][valid]
        proba = model.predict_proba(fixture_features(state, sims, home, away, prev_tier))[:, order]
        cumulative = np.cumsum(proba, axis=1)
        cumulative[:, -1] = 1.0
        outcome = (rng.random(len(sims))[:, None] > cumulative).sum(axis=1)

        lam_home = np.clip(state['attack'][sims, home] * state['defense'][sims, away] / LEAGUE_AVG_GOALS, 0.15, 6.0)
        lam_away = np.clip(state['attack'][sims, away] * state['defense'][sims, home] / LEAGUE_AVG_GOALS * 0.9, 0.1, 6.0)
        hg, ag = sample_scorelines(rng, outcome, lam_home, lam_away)
        if outcomes is not None:
            outcomes[sims, fixture_ids] = outcome
        sot_home = np.clip(state['sot_attack'][sims, home] * state['sot_defense'][sims, away] / LEAGUE_AVG_SOT, 0.5, 16.0)
        sot_away = np.clip(state['sot_attack'][sims, away] * state['sot_defense'][sims, home] / LEAGUE_AVG_SOT, 0.5, 16.0)
        home_sot = np.maximum(hg, rng.poisson(sot_home))
        away_sot = np.maximum(ag, rng.poisson(sot_away))

        home_points, away_points = _record(table, sims, home, away, hg, ag)
        _update_ratings(state, sims, home, away, hg, ag, home_sot, away_sot,
                        simulated_xg(hg, home_sot, 1.0), simulated_xg(ag, away_sot, 0.0))
        _push_form(state, sims, home, {'points': home_points.astype(float), 'gf': hg.astype(float), 'ga': ag.astype(float),
                                       'sot_for': home_sot.astype(float), 'sot_against': away_sot.astype(float)})
        _push_form(state, sims, away, {'points': away_points.astype(float), 'gf': ag.astype(float), 'ga': hg.astype(float),
                                       'sot_for': away_sot.astype(float), 'sot_against': home_sot.astype(float)})
    return table


def pack_rounds(schedules, index, fixture_index=None):
    n_rounds = max(len(schedule) for schedule in schedules)
    n_slots = max(len(rnd) for schedule in schedules for rnd in schedule)
    shape = (len(schedules), n_rounds, n_slots)
    home_slots = -np.ones(shape, dtype=int)
    away_slots = -np.ones(shape, dtype=int)
    fixture_slots = -np.ones(shape, dtype=int)
    for s, schedule in enumerate(schedules):
        for r, pairs in enumerate(schedule):
            for p, (home, away) in enumerate(pairs):
                home_slots[s, r, p] = index[home]
                away_slots[s, r, p] = index[away]
                if fixture_index is not None:
                    fixture_slots[s, r, p] = fixture_index[(home, away)]
    return home_slots, away_slots, fixture_slots


def _table_arrays(n_simulations, start, mutual=None, rule=None):
    table = {key: np.tile(np.asarray(start[key], dtype=int), (n_simulations, 1)) for key in TABLE_KEYS}
    if mutual is not None:
        for key in HEAD_TO_HEAD_KEYS:
            table[key] = np.tile(mutual[key], (n_simulations, 1, 1))
        if rule == 'spain':
            table['Restart'] = True
        if rule in LADDERS:
            for key in AWAY_KEYS:
                table[key] = np.tile(mutual[key], (n_simulations, 1, 1))
            table['Ladder'] = rule
    return table


def decide_playoffs(model, state, prev_tier, table, rng):
    positions = finishing_positions(table)
    n_sims, n_teams = positions.shape
    order = np.argsort(positions, axis=1)
    rows = np.arange(n_sims)
    classes = list(model.classes_)
    columns = [classes.index(outcome) for outcome in OUTCOME_ORDER]
    for flag, place, two_legs in [('TitleSwap', 1, False), ('SafetySwap', SAFETY_PLACE, True)]:
        table[flag] = np.zeros(n_sims, dtype=bool)
        if n_teams <= place:
            continue
        better = order[:, place - 1]
        worse = order[:, place]
        tied = np.nonzero(table['Points'][rows, better] == table['Points'][rows, worse])[0]
        if len(tied) == 0:
            continue
        at_home = model.predict_proba(fixture_features(state, tied, better[tied], worse[tied], prev_tier))[:, columns]
        keeps = at_home[:, 2] + 0.5 * at_home[:, 1]
        if two_legs:
            away = model.predict_proba(fixture_features(state, tied, worse[tied], better[tied], prev_tier))[:, columns]
            keeps = (keeps + away[:, 0] + 0.5 * away[:, 1]) / 2.0
        table[flag][tied] = rng.random(len(tied)) > keeps
    return table


def perturb_strength(state, sigma, seed):
    if sigma <= 0:
        return state
    noise = np.random.default_rng([seed, 1]).standard_normal(state['elo'].shape)
    state['elo'] = state['elo'] + sigma * noise
    return state


def run_simulations(model, history, current_season, current_teams, elo_ratings,
                    n_future_seasons, n_simulations, project_current=True, seed=42, schedule=None, elo_sigma=0.0,
                    head_to_head=LEAGUE['head_to_head']):
    rng = np.random.default_rng(seed)
    playoff_rng = np.random.default_rng([seed, 2])
    teams = list(current_teams)
    index = {team: i for i, team in enumerate(teams)}
    season_matches = history[(history['division'] == TOP_DIVISION) & (history['season'] == current_season)]
    previous_tiers = team_prev_tier_map(history, current_season)
    current_prev_tier = np.array([previous_tiers.get(team, 1.0) for team in teams])
    future_prev_tier = np.ones(len(teams))
    state = perturb_strength(init_state(history, elo_ratings, teams, n_simulations), elo_sigma, seed)
    tables = {}
    fixtures = []
    outcomes = np.zeros((n_simulations, 0), dtype=np.int8)

    if project_current:
        played = table_from_results(season_matches, teams)
        start = {key: [played[team][key] for team in teams] for key in TABLE_KEYS}
        mutual = head_to_head_from_results(season_matches, teams) if head_to_head else None
        table = _table_arrays(n_simulations, start, mutual, head_to_head)
        ordered, unscheduled = ordered_remaining_fixtures(season_matches, teams, schedule)
        fixtures = ordered + unscheduled
        if fixtures:
            fixture_index = {pair: i for i, pair in enumerate(fixtures)}
            outcomes = -np.ones((n_simulations, len(fixtures)), dtype=np.int8)
            fixed = rounds_in_order(ordered)
            schedules = [fixed + (group_into_rounds(unscheduled, rng) if unscheduled else []) for _ in range(n_simulations)]
            home_slots, away_slots, fixture_slots = pack_rounds(schedules, index, fixture_index)
            play_rounds(model, home_slots, away_slots, state, current_prev_tier, table, rng, fixture_slots, outcomes)
        if head_to_head == 'italy':
            decide_playoffs(model, state, current_prev_tier, table, playoff_rng)
        tables[current_season] = table

    for offset in range(n_future_seasons):
        mutual = head_to_head_from_results(season_matches.iloc[0:0], teams) if head_to_head else None
        table = _table_arrays(n_simulations, {key: [0] * len(teams) for key in TABLE_KEYS}, mutual, head_to_head)
        schedules = [round_robin_schedule(teams, rng) for _ in range(n_simulations)]
        home_slots, away_slots, _ = pack_rounds(schedules, index)
        play_rounds(model, home_slots, away_slots, state, future_prev_tier, table, rng)
        if head_to_head == 'italy':
            decide_playoffs(model, state, future_prev_tier, table, playoff_rng)
        tables[current_season + 1 + offset] = table
    return {'tables': tables, 'fixtures': fixtures, 'outcomes': outcomes, 'teams': teams}


def upcoming_features(history, elo_ratings, current_season, teams, fixtures):
    teams = list(teams)
    index = {team: i for i, team in enumerate(teams)}
    state = init_state(history, elo_ratings, teams, 1)
    previous_tiers = team_prev_tier_map(history, current_season)
    prev_tier = np.array([previous_tiers.get(team, 1.0) for team in teams])
    home = np.array([index[h] for h, _ in fixtures])
    away = np.array([index[a] for _, a in fixtures])
    return fixture_features(state, np.zeros(len(fixtures), dtype=int), home, away, prev_tier)


def predict_goals(model, history, elo_ratings, current_season, teams, fixtures):
    if not fixtures:
        return np.zeros((0, 2))
    return model.expected_goals(upcoming_features(history, elo_ratings, current_season, teams, fixtures))


def predict_fixtures(model, history, elo_ratings, current_season, teams, fixtures):
    if not fixtures:
        return np.zeros((0, 3))
    frame = upcoming_features(history, elo_ratings, current_season, teams, fixtures)
    classes = list(model.classes_)
    return model.predict_proba(frame)[:, [classes.index(o) for o in OUTCOME_ORDER]]


def head_to_head_positions(table):
    points = table['Points']
    goals_for = table['GoalsFor']
    goal_diff = goals_for - table['GoalsAgainst']
    n_sims, n_teams = points.shape
    tied = (points[:, :, None] == points[:, None, :]) & ~np.eye(n_teams, dtype=bool)[None, :, :]
    unfinished = (tied & (table['MutualPlayed'] < 2)).any(axis=2)
    group = tied | np.eye(n_teams, dtype=bool)[None, :, :]
    group_complete = ~(group & unfinished[:, None, :]).any(axis=2)
    mutual_points = np.where(group_complete, (table['MutualPoints'] * tied).sum(axis=2), 0)
    mutual_goal_diff = np.where(group_complete, (table['MutualGoalDiff'] * tied).sum(axis=2), 0)
    lots = np.random.default_rng(LOT_SEED).random((n_sims, n_teams))
    order = np.lexsort((lots, -goals_for, -goal_diff, -mutual_goal_diff, -mutual_points, -points), axis=1)
    positions = np.zeros((n_sims, n_teams), dtype=int)
    np.put_along_axis(positions, order, np.broadcast_to(np.arange(1, n_teams + 1), (n_sims, n_teams)), axis=1)
    rows = np.arange(n_sims)
    for flag, place in [('TitleSwap', 1), ('SafetySwap', SAFETY_PLACE)]:
        swap = table.get(flag)
        if swap is None or not swap.any():
            continue
        sims = rows[swap]
        first, second = order[sims, place - 1], order[sims, place]
        positions[sims, first] = place + 1
        positions[sims, second] = place
    return positions


def _restart_order(club_ids, mutual, goal_diff, goals_for, lots):
    if len(club_ids) == 1:
        return list(club_ids)
    ids = np.asarray(club_ids)
    among = np.ix_(ids, ids)
    meetings = mutual['MutualPlayed'][among]
    complete = bool(((meetings >= 2) | np.eye(len(ids), dtype=bool)).all())
    criteria = []
    if complete:
        if len(ids) > 2:
            criteria.append(mutual['MutualPoints'][among].sum(axis=1))
        criteria.append(mutual['MutualGoalDiff'][among].sum(axis=1))
    criteria.append(goal_diff[ids])
    criteria.append(goals_for[ids])
    for values in criteria:
        levels = np.unique(values)
        if len(levels) > 1:
            ordered = []
            for level in levels[::-1]:
                ordered.extend(_restart_order(ids[values == level], mutual, goal_diff, goals_for, lots))
            return ordered
    return list(ids[np.argsort(lots[ids], kind='mergesort')])


def restart_positions(table):
    points = table['Points']
    goals_for = table['GoalsFor']
    goal_diff = goals_for - table['GoalsAgainst']
    n_sims, n_teams = points.shape
    lots = np.random.default_rng(LOT_SEED).random((n_sims, n_teams))
    order = np.argsort(-points, axis=1, kind='mergesort')
    ranked = np.take_along_axis(points, order, axis=1)
    for s in np.nonzero((ranked[:, 1:] == ranked[:, :-1]).any(axis=1))[0]:
        mutual = {key: table[key][s] for key in HEAD_TO_HEAD_KEYS}
        start = 0
        while start < n_teams:
            end = start + 1
            while end < n_teams and ranked[s, end] == ranked[s, start]:
                end += 1
            if end - start > 1:
                order[s, start:end] = _restart_order(order[s, start:end], mutual, goal_diff[s], goals_for[s], lots[s])
            start = end
    positions = np.zeros((n_sims, n_teams), dtype=int)
    np.put_along_axis(positions, order, np.broadcast_to(np.arange(1, n_teams + 1), (n_sims, n_teams)), axis=1)
    return positions


def _ladder_order(ids, steps, table, s, totals, lots):
    ids = np.asarray(ids)
    if len(ids) == 1:
        return list(ids)
    if not steps:
        return list(ids[np.argsort(lots[ids], kind='mergesort')])
    step, rest = steps[0], steps[1:]
    among = np.ix_(ids, ids)
    complete = bool(((table['MutualPlayed'][s][among] >= 2) | np.eye(len(ids), dtype=bool)).all())
    meetings = {'mutual_points': 'MutualPoints', 'mutual_goal_diff': 'MutualGoalDiff', 'mutual_away_goals': 'MutualAwayGoals'}
    if step in meetings:
        if not complete:
            return _ladder_order(ids, rest, table, s, totals, lots)
        values = table[meetings[step]][s][among].sum(axis=1)
    elif step == 'away_goals' and table['Ladder'] == 'germany' and not complete:
        return _ladder_order(ids, rest, table, s, totals, lots)
    else:
        values = totals[step][s][ids]
    ordered = []
    for level in np.unique(values)[::-1]:
        ordered.extend(_ladder_order(ids[values == level], rest, table, s, totals, lots))
    return ordered


def ladder_positions(table):
    points = table['Points']
    n_sims, n_teams = points.shape
    totals = {'goals_for': table['GoalsFor'], 'goal_diff': table['GoalsFor'] - table['GoalsAgainst'], 'wins': table['Wins'],
              'away_goals': table['MutualAwayGoals'].sum(axis=2), 'away_wins': table['MutualAwayWins'].sum(axis=2)}
    steps = LADDERS[table['Ladder']]
    lots = np.random.default_rng(LOT_SEED).random((n_sims, n_teams))
    order = np.argsort(-points, axis=1, kind='mergesort')
    ranked = np.take_along_axis(points, order, axis=1)
    for s in np.nonzero((ranked[:, 1:] == ranked[:, :-1]).any(axis=1))[0]:
        start = 0
        while start < n_teams:
            end = start + 1
            while end < n_teams and ranked[s, end] == ranked[s, start]:
                end += 1
            if end - start > 1:
                order[s, start:end] = _ladder_order(order[s, start:end], steps, table, s, totals, lots[s])
            start = end
    positions = np.zeros((n_sims, n_teams), dtype=int)
    np.put_along_axis(positions, order, np.broadcast_to(np.arange(1, n_teams + 1), (n_sims, n_teams)), axis=1)
    return positions


def finishing_positions(table):
    if table.get('Ladder'):
        return ladder_positions(table)
    if table.get('Restart'):
        return restart_positions(table)
    if 'MutualPoints' in table:
        return head_to_head_positions(table)
    points = table['Points']
    goal_diff = table['GoalsFor'] - table['GoalsAgainst']
    n_sims, n_teams = points.shape
    positions = np.zeros((n_sims, n_teams), dtype=int)
    tiebreak = np.arange(n_teams)
    for s in range(n_sims):
        order = np.lexsort((tiebreak, -table['GoalsFor'][s], -goal_diff[s], -points[s]))
        positions[s, order] = np.arange(1, n_teams + 1)
    return positions


def summarize_simulations(results, current_teams, direct=LEAGUE['direct_relegation'], playoff=LEAGUE['playoff']):
    frames = []
    teams = list(current_teams)
    relegation_line = len(teams) - direct + 1
    for season, table in results['tables'].items():
        positions = finishing_positions(table)
        frame = pd.DataFrame({
            'Season': season,
            'Team': teams,
            'Points': table['Points'].mean(axis=0),
            'Wins': table['Wins'].mean(axis=0),
            'Draws': table['Draws'].mean(axis=0),
            'Losses': table['Losses'].mean(axis=0),
            'GoalsFor': table['GoalsFor'].mean(axis=0),
            'GoalsAgainst': table['GoalsAgainst'].mean(axis=0),
            'GoalDiff': (table['GoalsFor'] - table['GoalsAgainst']).mean(axis=0),
            'TitleProb': (positions == 1).mean(axis=0),
            'Top4Prob': (positions <= 4).mean(axis=0),
            'RelegationProb': (positions >= relegation_line).mean(axis=0),
        })
        if playoff:
            frame['PlayoffProb'] = (positions == relegation_line - 1).mean(axis=0)
        frame = frame.sort_values(['Points', 'GoalDiff'], ascending=False, kind='mergesort')
        frame['Rank'] = np.arange(1, len(teams) + 1)
        frames.append(frame)
    summary = pd.concat(frames, ignore_index=True)
    round_cols = ['Points', 'Wins', 'Draws', 'Losses', 'GoalsFor', 'GoalsAgainst', 'GoalDiff']
    summary[round_cols] = summary[round_cols].round(2)
    prob_cols = ['TitleProb', 'Top4Prob', 'RelegationProb'] + (['PlayoffProb'] if playoff else [])
    summary[prob_cols] = summary[prob_cols].round(4)
    cols = ['Season', 'Rank', 'Team', 'Points', 'Wins', 'Draws', 'Losses',
            'GoalsFor', 'GoalsAgainst', 'GoalDiff'] + prob_cols
    return summary[cols].reset_index(drop=True)
