import os
import pandas as pd
import numpy as np
from leagues import LEAGUE

BASE_ELO = 1500.0
ELO_K = 24.0
HOME_ADVANTAGE = 60.0
ELO_MARGIN_MULTIPLIER = 0.35
TIER_ADJUSTMENT = 330.0
FORM_WINDOW = 9
STRENGTH_RATE = 0.02
XG_SHARE = 0.7
SHOT_XG = {'on_target': 0.201, 'off_target': 0.076, 'corner': -0.019, 'home': 0.014, 'base': 0.010}
XG_HISTORY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'xg_history.csv')
XG_KEY = ['season', 'home_team_name', 'away_team_name']
STRENGTH_HOME_GOALS = 1.5
STRENGTH_AWAY_GOALS = 1.2
STRENGTH_ERROR_LIMIT = 3.0
STRENGTH_COLUMNS = ['home_goal_strength', 'away_goal_strength']
TOP_DIVISION = LEAGUE['name']

STAT_PAIRS = [
    ('home_team_score', 'away_team_score', 'gf', 'ga', 1.35),
    ('home_shots_on_target', 'away_shots_on_target', 'sot_for', 'sot_against', 4.5),
]

FEATURE_COLUMNS = [
    'elo_diff',
    'home_form_points', 'away_form_points',
    'home_form_gf', 'home_form_ga',
    'away_form_gf', 'away_form_ga',
    'home_form_sot_for', 'home_form_sot_against',
    'away_form_sot_for', 'away_form_sot_against',
    'home_prev_tier', 'away_prev_tier',
    'home_promoted_top', 'away_promoted_top',
] + STRENGTH_COLUMNS

def load_data(path):
    df = pd.read_csv(path, low_memory=False)
    df = df.dropna(subset=['home_team_name', 'away_team_name', 'home_team_score', 'away_team_score', 'result']).copy()
    df['home_team_score'] = df['home_team_score'].astype(int)
    df['away_team_score'] = df['away_team_score'].astype(int)
    df['match_date'] = pd.to_datetime(df['match_date'], errors='coerce')
    df = df.sort_values(['match_date', 'tier', 'match_id'], kind='mergesort').reset_index(drop=True)
    return add_xg_history(df)


def add_xg_history(df, path=XG_HISTORY_PATH):
    known = pd.read_csv(path).set_index(XG_KEY)[['home_xg', 'away_xg']]
    past = known.reindex(pd.MultiIndex.from_frame(df[XG_KEY]))
    df = df.copy()
    for column in ('home_xg', 'away_xg'):
        current = pd.to_numeric(df[column], errors='coerce') if column in df else pd.Series(np.nan, index=df.index)
        df[column] = current.where(current.notna() | (df['tier'] != 1), past[column].to_numpy())
    return df


def chance_quality(df, side):
    goals = df[f'{side}_team_score'].to_numpy(float)
    shots, on_target = df[f'{side}_shots'].to_numpy(float), df[f'{side}_shots_on_target'].to_numpy(float)
    corners = df[f'{side}_corners'].to_numpy(float)
    estimate = (SHOT_XG['on_target'] * on_target + SHOT_XG['off_target'] * (shots - on_target) + SHOT_XG['corner'] * corners
                + SHOT_XG['home'] * (side == 'home') + SHOT_XG['base'])
    recorded = (df['home_shots'] + df['away_shots']).to_numpy(float) > 0
    xg = df[f'{side}_xg'].to_numpy(float)
    return np.where(np.isfinite(xg), xg, np.where(recorded & np.isfinite(estimate), estimate, goals))


def performance(goals, xg):
    return XG_SHARE * xg + (1.0 - XG_SHARE) * goals


def compute_elo(df, k=ELO_K, home_adv=HOME_ADVANTAGE, margin_mult=ELO_MARGIN_MULTIPLIER):
    ratings = {}
    home_pre = np.empty(len(df))
    away_pre = np.empty(len(df))
    for i, row in enumerate(df.itertuples()):
        h, a = row.home_team_name, row.away_team_name
        rh = ratings.get(h, BASE_ELO)
        ra = ratings.get(a, BASE_ELO)
        home_pre[i] = rh
        away_pre[i] = ra
        expected_home = 1.0 / (1.0 + 10.0 ** (-((rh + home_adv) - ra) / 400.0))
        hs, as_ = row.home_team_score, row.away_team_score
        actual_home = 1.0 if hs > as_ else (0.0 if hs < as_ else 0.5)
        k_eff = k * (1.0 + margin_mult * np.log1p(abs(hs - as_)))
        delta = k_eff * (actual_home - expected_home)
        ratings[h] = rh + delta
        ratings[a] = ra - delta
    df = df.copy()
    df['home_elo'] = home_pre
    df['away_elo'] = away_pre
    df['elo_diff'] = df['home_elo'] - df['away_elo']
    return df, ratings

def _long_frame(df):
    rename_home = {'home_team_name': 'team'}
    rename_away = {'away_team_name': 'team'}
    for home_col, away_col, for_name, against_name, _ in STAT_PAIRS:
        rename_home[home_col] = for_name
        rename_home[away_col] = against_name
        rename_away[away_col] = for_name
        rename_away[home_col] = against_name
    source_cols = [p[0] for p in STAT_PAIRS] + [p[1] for p in STAT_PAIRS]
    home_part = df[['season', 'match_date', 'home_team_name'] + source_cols].rename(columns=rename_home)
    home_part['orig_index'] = df.index
    home_part['is_home'] = 1
    away_part = df[['season', 'match_date', 'away_team_name'] + source_cols].rename(columns=rename_away)
    away_part['orig_index'] = df.index
    away_part['is_home'] = 0
    long_df = pd.concat([home_part, away_part], ignore_index=True)
    long_df['points'] = np.where(long_df['gf'] > long_df['ga'], 3.0, np.where(long_df['gf'] == long_df['ga'], 1.0, 0.0))
    return long_df.sort_values(['team', 'match_date'], kind='mergesort').reset_index(drop=True)

def compute_rolling_form(df, window=FORM_WINDOW):
    long_df = _long_frame(df)
    fill_values = {'points': 1.35}
    for home_col, away_col, for_name, against_name, default in STAT_PAIRS:
        fill_values[for_name] = default
        fill_values[against_name] = default
    stat_cols = list(fill_values.keys())
    grouped = long_df.groupby('team', group_keys=False)
    for col in stat_cols:
        long_df[f'form_{col}'] = grouped[col].apply(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    long_df = long_df.fillna({f'form_{k}': v for k, v in fill_values.items()})
    form_cols = [f'form_{c}' for c in stat_cols]
    home_rows = long_df[long_df['is_home'] == 1].set_index('orig_index')[form_cols]
    away_rows = long_df[long_df['is_home'] == 0].set_index('orig_index')[form_cols]
    home_rows.columns = [f'home_{c}' for c in form_cols]
    away_rows.columns = [f'away_{c}' for c in form_cols]
    return df.join(home_rows).join(away_rows)

def season_tier_lookup(df):
    home = df[['season', 'home_team_name', 'tier']].rename(columns={'home_team_name': 'team'})
    away = df[['season', 'away_team_name', 'tier']].rename(columns={'away_team_name': 'team'})
    combined = pd.concat([home, away], ignore_index=True)
    return combined.groupby(['team', 'season'])['tier'].min().reset_index()

def compute_prev_tier(df):
    season_tier = season_tier_lookup(df)
    season_tier['season'] = season_tier['season'] + 1
    season_tier = season_tier.rename(columns={'tier': 'prev_tier'})
    df = df.merge(season_tier, left_on=['home_team_name', 'season'], right_on=['team', 'season'], how='left')
    df = df.drop(columns=['team']).rename(columns={'prev_tier': 'home_prev_tier'})
    df = df.merge(season_tier, left_on=['away_team_name', 'season'], right_on=['team', 'season'], how='left')
    df = df.drop(columns=['team']).rename(columns={'prev_tier': 'away_prev_tier'})
    df['home_prev_tier'] = df['home_prev_tier'].fillna(5.0)
    df['away_prev_tier'] = df['away_prev_tier'].fillna(5.0)
    df['home_promoted_top'] = promoted_to_top(df['tier'], df['home_prev_tier'])
    df['away_promoted_top'] = promoted_to_top(df['tier'], df['away_prev_tier'])
    return df

def promoted_to_top(tier, prev_tier):
    return ((tier == 1) & (prev_tier == 2)).astype(float)

def expected_goals(home_attack, home_defence, away_attack, away_defence):
    return (STRENGTH_HOME_GOALS * np.exp(home_attack - away_defence),
            STRENGTH_AWAY_GOALS * np.exp(away_attack - home_defence))


def strength_errors(home_performance, away_performance, expected_home, expected_away):
    return (np.clip((home_performance - expected_home) / STRENGTH_HOME_GOALS, -STRENGTH_ERROR_LIMIT, STRENGTH_ERROR_LIMIT),
            np.clip((away_performance - expected_away) / STRENGTH_HOME_GOALS, -STRENGTH_ERROR_LIMIT, STRENGTH_ERROR_LIMIT))


def goal_strengths(df):
    attack, defence = {}, {}
    before = np.empty((len(df), 2))
    home_level = performance(df['home_team_score'].to_numpy(float), chance_quality(df, 'home'))
    away_level = performance(df['away_team_score'].to_numpy(float), chance_quality(df, 'away'))
    for i, (home, away, home_value, away_value) in enumerate(zip(df['home_team_name'], df['away_team_name'], home_level, away_level)):
        for team in (home, away):
            attack.setdefault(team, 0.0)
            defence.setdefault(team, 0.0)
        expected_home, expected_away = expected_goals(attack[home], defence[home], attack[away], defence[away])
        before[i] = np.log(expected_home), np.log(expected_away)
        error_home, error_away = strength_errors(home_value, away_value, expected_home, expected_away)
        attack[home] += STRENGTH_RATE * float(error_home)
        defence[away] -= STRENGTH_RATE * float(error_home)
        attack[away] += STRENGTH_RATE * float(error_away)
        defence[home] -= STRENGTH_RATE * float(error_away)
    return before, attack, defence


def engineer_features(df):
    df, elo_ratings = compute_elo(df)
    df = compute_rolling_form(df)
    df = compute_prev_tier(df)
    before, _, _ = goal_strengths(df)
    df[STRENGTH_COLUMNS[0]] = before[:, 0]
    df[STRENGTH_COLUMNS[1]] = before[:, 1]
    return df, elo_ratings

def team_prev_tier_map(df, season):
    season_tier = season_tier_lookup(df)
    previous = season_tier[season_tier['season'] == season - 1]
    return dict(zip(previous['team'], previous['tier'].astype(float)))
