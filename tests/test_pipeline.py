import datetime
import os
import re
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import dashboard
import live_page
import features
import insights
import leagues
import uefa_data
import main
import models
import pipeline_checks
import schedule
import simulate
import site_builder
import update_data

DATA_PATH = os.path.join(ROOT, 'data', 'matches.csv')
PROJECTION_PATH = os.path.join(ROOT, 'predictions', 'epl_season_projection.csv')
TEAMS_PER_SEASON = 20


@pytest.fixture(scope='module')
def matches():
    return pd.read_csv(DATA_PATH, low_memory=False)


@pytest.fixture(scope='module')
def projection():
    if not os.path.exists(PROJECTION_PATH):
        pytest.skip('projection not generated yet')
    return pd.read_csv(PROJECTION_PATH)


def test_no_duplicate_fixtures(matches):
    duplicates = matches.duplicated(subset=['season', 'tier', 'home_team_name', 'away_team_name'])
    assert duplicates.sum() == 0


def test_no_missing_values(matches):
    required = [c for c in matches.columns if c not in update_data.OPTIONAL_COLUMNS]
    assert matches[required].isna().sum().sum() == 0


def test_closing_odds_are_stored_and_sensible(matches):
    priced = matches[matches['season'] >= 2019]
    odds = priced[['odds_home', 'odds_draw', 'odds_away']]
    assert odds.notna().all().all()
    assert (odds > 1.0).all().all()
    overround = (1.0 / odds).sum(axis=1)
    assert overround.between(0.9, 1.25).all()
    assert overround[priced['division'] == 'Premier League'].between(1.0, 1.15).all()


def test_score_column_matches_goals(matches):
    rebuilt = matches['home_team_score'].astype(str) + '-' + matches['away_team_score'].astype(str)
    assert (matches['score'] == rebuilt).all()


def test_result_labels_are_consistent(matches):
    home_wins = matches[matches['result'] == 'home team win']
    away_wins = matches[matches['result'] == 'away team win']
    draws = matches[matches['result'] == 'draw']
    assert (home_wins['home_team_score'] > home_wins['away_team_score']).all()
    assert (away_wins['away_team_score'] > away_wins['home_team_score']).all()
    assert (draws['home_team_score'] == draws['away_team_score']).all()


def test_key_ids_are_sequential(matches):
    assert list(matches['key_id']) == list(range(1, len(matches) + 1))


def test_completed_seasons_have_full_fixture_lists(matches):
    top = matches[matches['division'] == 'Premier League']
    current = top['season'].max()
    for season, group in top[top['season'] < current].groupby('season'):
        assert len(group) == 380, f'season {season} has {len(group)} matches'


def test_result_of_helper():
    assert update_data.result_of(2, 1) == 'home team win'
    assert update_data.result_of(0, 3) == 'away team win'
    assert update_data.result_of(1, 1) == 'draw'


def test_season_code_formatting():
    assert update_data.season_code(2026) == '2627'
    assert update_data.season_code(1999) == '9900'


def test_current_season_year_boundaries():
    import datetime
    assert update_data.current_season_year(datetime.date(2026, 8, 20)) == 2026
    assert update_data.current_season_year(datetime.date(2027, 5, 20)) == 2026
    assert update_data.current_season_year(datetime.date(2027, 7, 1)) == 2027


def test_exit_code_constants_are_distinct():
    codes = {update_data.STATUS_UPDATED, update_data.STATUS_UNCHANGED, update_data.STATUS_SOURCE_ERROR}
    assert codes == {0, 1, 2}


def test_rolling_form_does_not_leak_current_match():
    rows = []
    for index, goals in enumerate([1, 2, 3, 4], start=1):
        rows.append({
            'season': 2026, 'tier': 1, 'division': 'Premier League',
            'match_id': f'M-2026-1-{index:03d}', 'match_date': f'2026-08-0{index}',
            'home_team_name': 'Alpha', 'away_team_name': f'Team{index}',
            'home_team_score': goals, 'away_team_score': 0,
            'home_shots_on_target': goals + 2, 'away_shots_on_target': 1,
            'result': 'home team win',
        })
    frame = pd.DataFrame(rows)
    frame['match_date'] = pd.to_datetime(frame['match_date'])
    enriched = features.compute_rolling_form(frame, window=5)
    assert enriched.iloc[0]['home_form_gf'] == pytest.approx(1.35)
    assert enriched.iloc[1]['home_form_gf'] == pytest.approx(1.0)
    assert enriched.iloc[3]['home_form_gf'] == pytest.approx(2.0)


def test_remaining_fixtures_excludes_played_games():
    teams = ['A', 'B', 'C']
    played = pd.DataFrame([{'home_team_name': 'A', 'away_team_name': 'B'}])
    remaining = simulate.remaining_fixtures(played, teams)
    assert ('A', 'B') not in remaining
    assert ('B', 'A') in remaining
    assert len(remaining) == len(teams) * (len(teams) - 1) - 1


def test_round_robin_is_a_complete_double_schedule():
    teams = [f'T{i}' for i in range(20)]
    rounds = simulate.round_robin_schedule(teams, np.random.default_rng(0))
    fixtures = [pair for rnd in rounds for pair in rnd]
    assert len(fixtures) == 380
    assert len(set(fixtures)) == 380
    for rnd in rounds:
        appearing = [team for pair in rnd for team in pair]
        assert len(appearing) == len(set(appearing))


def test_table_from_results_counts_points_correctly():
    teams = ['A', 'B']
    played = pd.DataFrame([
        {'home_team_name': 'A', 'away_team_name': 'B', 'home_team_score': 2, 'away_team_score': 0},
        {'home_team_name': 'B', 'away_team_name': 'A', 'home_team_score': 1, 'away_team_score': 1},
    ])
    table = simulate.table_from_results(played, teams)
    assert table['A']['Points'] == 4
    assert table['B']['Points'] == 1
    assert table['A']['GoalsFor'] == 3
    assert table['A']['Played'] == 2


def test_projection_has_one_row_per_team(projection):
    for season, group in projection.groupby('Season'):
        assert len(group) == TEAMS_PER_SEASON, f'season {season} has {len(group)} teams'


def test_projection_probabilities_sum_correctly(projection):
    for season, group in projection.groupby('Season'):
        assert group['TitleProb'].sum() == pytest.approx(1.0, abs=0.02)
        assert group['Top4Prob'].sum() == pytest.approx(4.0, abs=0.05)
        assert group['RelegationProb'].sum() == pytest.approx(3.0, abs=0.05)


def test_projection_covers_a_full_season(projection):
    played = projection['Wins'] + projection['Draws'] + projection['Losses']
    assert played.round(1).eq(38.0).all()


def test_projected_goal_difference_nets_out(projection):
    for season, group in projection.groupby('Season'):
        assert abs(group['GoalDiff'].sum()) < 1.0


def test_dashboard_renders_every_team(projection):
    season = projection['Season'].min()
    page = dashboard.build_page(projection, season, {
        'status_line': 'test render',
        'played': 40,
        'total': 380,
        'simulations': 40,
        'accuracy': '53.3%',
        'last_match_date': pd.Timestamp('2026-09-14'),
        'standings': None,
        'form': None,
        'history': None,
    })
    assert page.count('<tr class=') == TEAMS_PER_SEASON
    assert '{' not in page.split('<style>')[0]
    assert page.rstrip().endswith('</html>')


def test_history_only_records_when_new_matches_are_played(tmp_path, monkeypatch):
    path = tmp_path / 'history.csv'
    projection = pd.DataFrame([
        {'Season': 2026, 'Team': 'Alpha', 'Rank': 1, 'Points': 80.0,
         'TitleProb': 0.7, 'Top4Prob': 1.0, 'RelegationProb': 0.0},
        {'Season': 2026, 'Team': 'Beta', 'Rank': 2, 'Points': 70.0,
         'TitleProb': 0.3, 'Top4Prob': 1.0, 'RelegationProb': 0.0},
    ])

    class FixedDate(datetime.date):
        current = datetime.date(2026, 9, 15)

        @classmethod
        def today(cls):
            return cls.current

    monkeypatch.setattr(main.datetime, 'date', FixedDate)

    main.record_history(projection, 2026, 40, path=str(path))
    after_first = path.read_text()

    FixedDate.current = datetime.date(2026, 9, 18)
    main.record_history(projection, 2026, 40, path=str(path))
    assert path.read_text() == after_first

    main.record_history(projection, 2026, 50, path=str(path))
    stored = pd.read_csv(path)
    assert sorted(stored['matches_played'].unique()) == [40, 50]
    assert sorted(stored['recorded_on'].unique()) == ['2026-09-15', '2026-09-18']


def test_history_replaces_same_day_entry(tmp_path):
    path = tmp_path / 'history.csv'
    projection = pd.DataFrame([
        {'Season': 2026, 'Team': 'Alpha', 'Rank': 1, 'Points': 80.0,
         'TitleProb': 0.7, 'Top4Prob': 1.0, 'RelegationProb': 0.0},
    ])
    main.record_history(projection, 2026, 40, path=str(path))
    main.record_history(projection, 2026, 50, path=str(path))
    stored = pd.read_csv(path)
    assert len(stored) == 1
    assert stored['matches_played'].iloc[0] == 50

def test_history_records_when_odds_move_without_new_matches(tmp_path, monkeypatch):
    path = tmp_path / 'history.csv'

    def make(title_alpha):
        return pd.DataFrame([
            {'Season': 2026, 'Team': 'Alpha', 'Rank': 1, 'Points': 80.0,
             'TitleProb': title_alpha, 'Top4Prob': 1.0, 'RelegationProb': 0.0},
            {'Season': 2026, 'Team': 'Beta', 'Rank': 2, 'Points': 70.0,
             'TitleProb': 1 - title_alpha, 'Top4Prob': 1.0, 'RelegationProb': 0.0},
        ])

    class FixedDate(datetime.date):
        current = datetime.date(2026, 9, 15)

        @classmethod
        def today(cls):
            return cls.current

    monkeypatch.setattr(main.datetime, 'date', FixedDate)

    main.record_history(make(0.6), 2026, 40, path=str(path))
    FixedDate.current = datetime.date(2026, 9, 18)
    main.record_history(make(0.45), 2026, 40, path=str(path))
    stored = pd.read_csv(path)
    assert sorted(stored['recorded_on'].unique()) == ['2026-09-15', '2026-09-18']
    assert sorted(stored['matches_played'].unique()) == [40]


@pytest.fixture(scope='module')
def engineered():
    frame = features.load_data(DATA_PATH)
    enriched, _ = features.engineer_features(frame)
    return enriched


def test_simulation_features_match_training_features(engineered):
    top = engineered[(engineered['division'] == 'Premier League') & (engineered['season'] < engineered['season'].max())]
    season = int(top['season'].max())
    season_top = top[top['season'] == season]
    match_day = season_top['match_date'].sort_values().iloc[len(season_top) // 2]
    fixtures = season_top[season_top['match_date'] == match_day]
    history = engineered[engineered['match_date'] < match_day]
    _, ratings = features.compute_elo(history)
    teams = sorted(set(fixtures['home_team_name']) | set(fixtures['away_team_name']))
    index = {team: i for i, team in enumerate(teams)}
    state = simulate.init_state(history, ratings, teams, 1)
    previous = features.team_prev_tier_map(history, season)
    prev_tier = np.array([previous.get(team, 1.0) for team in teams])
    home = np.array([index[t] for t in fixtures['home_team_name']])
    away = np.array([index[t] for t in fixtures['away_team_name']])
    simulated = simulate.fixture_features(state, np.zeros(len(home), dtype=int), home, away, prev_tier)
    expected = fixtures[features.FEATURE_COLUMNS].reset_index(drop=True)
    assert list(simulated.columns) == features.FEATURE_COLUMNS
    np.testing.assert_allclose(simulated.values, expected.values, rtol=1e-9, atol=1e-9)


def test_promoted_flag_only_marks_top_flight_newcomers():
    tier = pd.Series([1, 1, 1, 2, 2])
    prev = pd.Series([2.0, 1.0, 3.0, 3.0, 2.0])
    assert features.promoted_to_top(tier, prev).tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]


def test_warm_up_seasons_are_not_training_rows(engineered):
    train = main.training_rows(engineered)
    assert train['season'].min() == main.FIRST_TRAINING_SEASON
    assert engineered['season'].min() < main.FIRST_TRAINING_SEASON


def test_evaluation_folds_do_not_overlap(engineered):
    top = engineered[engineered['division'] == 'Premier League']
    folds = main.rolling_origin_folds(top)
    seen = set()
    for _, cutoff, test_index in folds:
        assert seen.isdisjoint(test_index)
        seen.update(test_index)
        assert (top.loc[test_index, 'match_date'] >= cutoff).all()
        assert top.loc[test_index, 'season'].min() >= main.FIRST_HELD_OUT_SEASON + 1


def test_sampled_scorelines_respect_the_drawn_outcome():
    rng = np.random.default_rng(0)
    outcome = np.tile([0, 1, 2], 4000)
    lam_home = np.full(len(outcome), 4.0)
    lam_away = np.full(len(outcome), 0.2)
    hg, ag = simulate.sample_scorelines(rng, outcome, lam_home, lam_away)
    drawn = np.where(hg > ag, 2, np.where(hg < ag, 0, 1))
    assert (drawn == outcome).all()
    assert (hg >= 0).all() and (ag >= 0).all()


class _FixedModel:
    classes_ = np.array(['away team win', 'draw', 'home team win'])

    def predict_proba(self, frame):
        return np.tile([0.3, 0.25, 0.45], (len(frame), 1))


def test_simulated_seasons_are_complete_and_consistent(engineered):
    season = int(engineered['season'].max())
    top = engineered[(engineered['division'] == 'Premier League') & (engineered['season'] == season - 1)]
    teams = sorted(set(top['home_team_name']))
    history = engineered[engineered['season'] < season]
    _, ratings = features.compute_elo(history)
    results = simulate.run_simulations(_FixedModel(), history, season - 1, teams, ratings,
                                       n_future_seasons=1, n_simulations=50, project_current=True)
    for table in results['tables'].values():
        played = table['Wins'] + table['Draws'] + table['Losses']
        assert (played == 38).all()
        assert (table['Points'] == 3 * table['Wins'] + table['Draws']).all()
        assert (table['GoalsFor'].sum(axis=1) == table['GoalsAgainst'].sum(axis=1)).all()
        assert (table['Wins'].sum(axis=1) == table['Losses'].sum(axis=1)).all()
    summary = simulate.summarize_simulations(results, teams)
    for _, group in summary.groupby('Season'):
        assert group['TitleProb'].sum() == pytest.approx(1.0)
        assert group['RelegationProb'].sum() == pytest.approx(3.0)


def _schedule_entries(teams, start='2026-08-01'):
    rounds = simulate.round_robin_schedule(teams, np.random.default_rng(3))
    entries = []
    day = pd.Timestamp(start, tz='UTC')
    for number, pairs in enumerate(rounds, start=1):
        for home, away in pairs:
            entries.append({'RoundNumber': number, 'DateUtc': (day + datetime.timedelta(days=7 * number)).strftime('%Y-%m-%d %H:%M:%SZ'),
                            'HomeTeam': home, 'AwayTeam': away})
    return entries


def test_schedule_aliases_reach_canonical_names():
    assert schedule.schedule_name('Man Utd') == 'Manchester United'
    assert schedule.schedule_name('Spurs') == 'Tottenham Hotspur'
    assert schedule.schedule_name("Nott'm Forest") == 'Nottingham Forest'
    assert schedule.schedule_name('Brighton') == 'Brighton & Hove Albion'


def test_schedule_alias_maps_sheffield_utd():
    assert schedule.schedule_name('Sheffield Utd') == 'Sheffield United'


def test_schedule_validation_accepts_a_full_season_and_rejects_gaps():
    teams = [f'Club{i}' for i in range(20)]
    frame = schedule.parse_schedule(_schedule_entries(teams), 2026)
    assert schedule.schedule_problems(frame) == []
    assert schedule.schedule_problems(frame.iloc[1:]) != []
    duplicated = pd.concat([frame.iloc[1:], frame.iloc[[1]]], ignore_index=True)
    assert 'duplicate fixtures' in schedule.schedule_problems(duplicated)


def test_load_schedule_requires_the_current_clubs(tmp_path):
    teams = [f'Club{i}' for i in range(20)]
    path = tmp_path / 'fixtures.csv'
    schedule.parse_schedule(_schedule_entries(teams), 2026).to_csv(path, index=False)
    assert schedule.load_schedule(2026, teams, str(path)) is not None
    assert schedule.load_schedule(2026, teams[:-1] + ['Other'], str(path)) is None
    assert schedule.load_schedule(2025, teams, str(path)) is None


def test_rounds_in_order_keep_order_and_never_double_book():
    fixtures = [('A', 'B'), ('C', 'D'), ('A', 'C'), ('B', 'D'), ('E', 'F'), ('A', 'D')]
    rounds = simulate.rounds_in_order(fixtures)
    assert [pair for rnd in rounds for pair in rnd] == fixtures
    for rnd in rounds:
        clubs = [club for pair in rnd for club in pair]
        assert len(clubs) == len(set(clubs))


def test_ordered_fixtures_skip_played_games():
    teams = ['A', 'B', 'C']
    played = pd.DataFrame([{'home_team_name': 'A', 'away_team_name': 'B'}])
    sched = pd.DataFrame({'kickoff_utc': pd.to_datetime(['2026-08-01', '2026-08-08', '2026-08-15', '2026-08-22', '2026-08-29', '2026-09-05'], utc=True),
                          'home_team_name': ['A', 'C', 'B', 'C', 'A', 'B'], 'away_team_name': ['B', 'A', 'C', 'B', 'C', 'A']})
    ordered, unscheduled = simulate.ordered_remaining_fixtures(played, teams, sched)
    assert ordered == [('C', 'A'), ('B', 'C'), ('C', 'B'), ('A', 'C'), ('B', 'A')]
    assert unscheduled == []


def test_simulated_outcomes_rebuild_the_tables_and_stakes_are_consistent(engineered, monkeypatch):
    monkeypatch.setattr(insights, 'MIN_STAKE_SAMPLES', 1)
    season = int(engineered['season'].max())
    top = engineered[(engineered['division'] == 'Premier League') & (engineered['season'] == season - 1)]
    teams = sorted(set(top['home_team_name']))
    history = engineered[engineered['season'] < season]
    _, ratings = features.compute_elo(history)
    partial = top.sort_values('match_date').head(100)
    frame = history[~history.index.isin(top.index.difference(partial.index))]
    results = simulate.run_simulations(_FixedModel(), frame, season - 1, teams, ratings,
                                       n_future_seasons=0, n_simulations=400, project_current=True)
    table = results['tables'][season - 1]
    assert results['outcomes'].shape == (400, 280)
    assert (results['outcomes'] >= 0).all()
    index = {team: i for i, team in enumerate(teams)}
    banked = simulate.table_from_results(partial, teams)
    points = np.tile([banked[t]['Points'] for t in teams], (400, 1))
    for j, (home, away) in enumerate(results['fixtures']):
        outcome = results['outcomes'][:, j]
        points[:, index[home]] += np.where(outcome == 2, 3, np.where(outcome == 1, 1, 0))
        points[:, index[away]] += np.where(outcome == 0, 3, np.where(outcome == 1, 1, 0))
    assert (points == table['Points']).all()

    fixture = results['fixtures'][0]
    stake = insights.match_stakes(results, season - 1, [fixture])[0]
    outcome = results['outcomes'][:, 0]
    checked = 0
    for team, entry in stake.items():
        if entry is None or None in (entry['home_win'], entry['draw'], entry['away_win']):
            continue
        checked += 1
        shares = [(outcome == code).mean() for code in (2, 1, 0)]
        parts = [entry['home_win'], entry['draw'], entry['away_win']]
        assert sum(s * p for s, p in zip(shares, parts)) == pytest.approx(entry['overall'], abs=1e-9)
    assert checked == 2


def test_prediction_log_keeps_first_date_until_the_forecast_changes(tmp_path):
    path = str(tmp_path / 'log.csv')
    row = {'predicted_on': '2026-10-01', 'season': 2026, 'kickoff_utc': '2026-10-10 11:30',
           'home_team_name': 'A', 'away_team_name': 'B', 'p_home': 0.5, 'p_draw': 0.3, 'p_away': 0.2}
    insights.update_prediction_log([row], '2026-10-01', path)
    insights.update_prediction_log([dict(row, predicted_on='2026-10-02')], '2026-10-02', path)
    assert pd.read_csv(path)['predicted_on'].tolist() == ['2026-10-01']
    insights.update_prediction_log([dict(row, predicted_on='2026-10-03', p_home=0.55, p_draw=0.25)], '2026-10-03', path)
    stored = pd.read_csv(path)
    assert stored['predicted_on'].tolist() == ['2026-10-03']
    assert stored['p_home'].tolist() == [0.55]
    other = dict(row, home_team_name='C', away_team_name='D', kickoff_utc='2026-10-17 14:00')
    insights.update_prediction_log([other], '2026-10-04', path)
    assert len(pd.read_csv(path)) == 2


def test_prediction_log_scoring_matches_hand_calculation():
    log = pd.DataFrame([{'predicted_on': '2026-10-01', 'season': 2026, 'home_team_name': 'A', 'away_team_name': 'B',
                         'p_home': 0.6, 'p_draw': 0.25, 'p_away': 0.15},
                        {'predicted_on': '2026-10-01', 'season': 2026, 'home_team_name': 'C', 'away_team_name': 'D',
                         'p_home': 0.3, 'p_draw': 0.3, 'p_away': 0.4}])
    played = pd.DataFrame([{'division': 'Premier League', 'season': 2026, 'home_team_name': 'A', 'away_team_name': 'B',
                            'result': 'home team win', 'odds_home': 1.5, 'odds_draw': 4.0, 'odds_away': 6.0},
                           {'division': 'Premier League', 'season': 2026, 'home_team_name': 'C', 'away_team_name': 'D',
                            'result': 'draw', 'odds_home': 2.5, 'odds_draw': 3.2, 'odds_away': 2.9}])
    scored = insights.score_prediction_log(log, played)
    assert scored['matches'] == 2
    assert scored['accuracy'] == pytest.approx(0.5)
    assert scored['log_loss'] == pytest.approx(-(np.log(0.6) + np.log(0.3)) / 2)
    implied = 1 / np.array([1.5, 4.0, 6.0])
    assert insights.bookmaker_probabilities(played)[0] == pytest.approx(implied[::-1] / implied.sum())


def test_upcoming_fixtures_take_the_next_round_only():
    sched = pd.DataFrame({'round': [1, 1, 2, 2, 3], 'home_team_name': ['A', 'C', 'A', 'B', 'A'],
                          'away_team_name': ['B', 'D', 'C', 'D', 'D'],
                          'kickoff_utc': pd.to_datetime(['2026-08-01', '2026-08-02', '2026-08-08', '2026-08-09', '2026-08-15'], utc=True)})
    played = pd.DataFrame([{'home_team_name': 'A', 'away_team_name': 'B'}])
    upcoming = insights.upcoming_fixtures(sched, played, pd.Timestamp('2026-08-03', tz='UTC'))
    assert [(h, a) for _, h, a, _ in upcoming] == [('A', 'C'), ('B', 'D')]
    assert insights.upcoming_fixtures(None, played, pd.Timestamp('2026-08-03', tz='UTC')) == []


def test_site_writes_every_page_and_valid_json(projection, tmp_path):
    import json
    season = int(projection['Season'].min())
    teams = projection[projection['Season'] == season]['Team'].tolist()
    meta = {'status_line': 'test', 'played': 50, 'total': 380, 'simulations': 100, 'accuracy': '53.1%',
            'last_match_date': pd.Timestamp('2026-09-20'), 'standings': None, 'form': None, 'history': None,
            'positions': None, 'upcoming': [], 'clubs': {}, 'metrics': None, 'live_score': None, 'generated': '2026-10-01'}
    site_builder.write_site(projection, season, meta, str(tmp_path))
    live_page.write_live_page(str(tmp_path))
    for page in ['index.html', 'matches.html', 'accuracy.html', 'methodology.html', 'clubs/index.html']:
        text = (tmp_path / page).read_text()
        assert text.rstrip().endswith('</html>')
        assert '{' not in text.split('<style>')[0]
    for team in teams:
        assert (tmp_path / 'clubs' / f'{dashboard.club_slug(team)}.html').exists()
    for name in ['projection.json', 'fixtures.json', 'accuracy.json']:
        json.loads((tmp_path / 'api' / name).read_text())
    assert (tmp_path / '404.html').read_text().rstrip().endswith('</html>')
    import xml.dom.minidom
    sitemap = xml.dom.minidom.parse(str(tmp_path / 'sitemap.xml'))
    locations = [node.firstChild.data for node in sitemap.getElementsByTagName('loc')]
    assert len(locations) == len(teams) + 6
    for location in locations:
        relative = location[len(dashboard.SITE_URL):] or 'index.html'
        assert (tmp_path / relative).exists()
    assert len(json.loads((tmp_path / 'api' / 'projection.json').read_text())['teams']) == len(teams)
    assert (tmp_path / '404.html').read_text().rstrip().endswith('</html>')
    import xml.dom.minidom
    sitemap = xml.dom.minidom.parse(str(tmp_path / 'sitemap.xml'))
    locations = [node.firstChild.data for node in sitemap.getElementsByTagName('loc')]
    assert len(locations) == 5 + 1 + len(teams)
    assert all(loc.startswith(dashboard.SITE_URL) for loc in locations)


def test_club_slugs_are_unique_and_url_safe(projection):
    teams = projection['Team'].unique()
    slugs = [dashboard.club_slug(t) for t in teams]
    assert len(set(slugs)) == len(slugs)
    assert all(s and all(ch.isalnum() or ch == '-' for ch in s) for s in slugs)


def _season_fixtures(teams, season=2026, start='2026-08-01'):
    return schedule.parse_schedule(_schedule_entries(teams, start), season)


def _top_results(fixtures, played):
    rows = fixtures.iloc[:played].copy()
    rows['division'] = 'Premier League'
    rows['tier'] = 1
    rows['match_date'] = pd.to_datetime(rows['kickoff_utc']).dt.strftime('%Y-%m-%d')
    return rows[['season', 'tier', 'division', 'match_date', 'home_team_name', 'away_team_name']]


def test_health_check_accepts_a_complete_current_fixture_list():
    teams = [f'Club{i}' for i in range(20)]
    fixtures = _season_fixtures(teams)
    assert pipeline_checks.fixture_list_problems(fixtures, _top_results(fixtures, 30), 2026) == []


def test_health_check_fails_on_a_missing_or_empty_fixture_list():
    teams = [f'Club{i}' for i in range(20)]
    results = _top_results(_season_fixtures(teams), 30)
    assert pipeline_checks.fixture_list_problems(None, results, 2026) != []
    assert pipeline_checks.fixture_list_problems(_season_fixtures(teams).iloc[0:0], results, 2026) != []


def test_health_check_fails_on_a_fixture_list_for_another_season():
    teams = [f'Club{i}' for i in range(20)]
    fixtures = _season_fixtures(teams, season=2025)
    problems = pipeline_checks.fixture_list_problems(fixtures, _top_results(fixtures, 0), 2026)
    assert any('stale' in problem for problem in problems)


def test_health_check_fails_when_clubs_or_fixtures_are_not_20_and_380():
    teams = [f'Club{i}' for i in range(20)]
    fixtures = _season_fixtures(teams)
    short = pipeline_checks.fixture_list_problems(fixtures.iloc[1:], _top_results(fixtures, 0), 2026)
    assert any('379 fixtures' in problem for problem in short)
    nineteen = fixtures[(fixtures['home_team_name'] != 'Club19') & (fixtures['away_team_name'] != 'Club19')]
    problems = pipeline_checks.fixture_list_problems(nineteen, _top_results(fixtures, 0), 2026)
    assert any('19 clubs' in problem for problem in problems)


def test_health_check_fails_when_a_club_with_results_is_not_in_the_fixture_list():
    teams = [f'Club{i}' for i in range(20)]
    fixtures = _season_fixtures(teams)
    results = _top_results(fixtures, 10)
    results.iloc[0, results.columns.get_loc('home_team_name')] = 'Stranger'
    problems = pipeline_checks.fixture_list_problems(fixtures, results, 2026)
    assert any('Stranger' in problem for problem in problems)


def test_stale_guard_fails_when_played_fixtures_have_no_results():
    teams = [f'Club{i}' for i in range(20)]
    fixtures = _season_fixtures(teams)
    results = _top_results(fixtures, 50)
    newest = pd.to_datetime(results['match_date']).max()
    now = newest + pd.Timedelta(days=15, hours=17)
    assert pipeline_checks.stale_results_problem(results, fixtures, now) is not None


def test_stale_guard_passes_with_recent_results():
    teams = [f'Club{i}' for i in range(20)]
    fixtures = _season_fixtures(teams)
    results = _top_results(fixtures, 50)
    now = pd.to_datetime(results['match_date']).max() + pd.Timedelta(days=3, hours=17)
    assert pipeline_checks.stale_results_problem(results, fixtures, now) is None


def test_stale_guard_passes_through_a_break_with_no_fixtures():
    teams = [f'Club{i}' for i in range(20)]
    fixtures = _season_fixtures(teams)
    results = _top_results(fixtures, 50)
    newest = pd.to_datetime(results['match_date']).max()
    later = pd.to_datetime(fixtures['kickoff_utc']) > newest + pd.Timedelta(days=1)
    gap = pd.to_datetime(fixtures['kickoff_utc']) < newest + pd.Timedelta(days=16)
    fixtures = fixtures[~(later & gap)]
    now = newest + pd.Timedelta(days=15, hours=17)
    assert (now - newest).days > pipeline_checks.MAX_RESULT_AGE_DAYS
    assert pipeline_checks.stale_results_problem(results, fixtures, now) is None


def test_stale_guard_passes_after_the_season_ends():
    teams = [f'Club{i}' for i in range(20)]
    fixtures = _season_fixtures(teams)
    results = _top_results(fixtures, 380)
    now = pd.to_datetime(results['match_date']).max() + pd.Timedelta(days=40)
    assert pipeline_checks.stale_results_problem(results, fixtures, now) is None


def test_run_checks_reports_problems_from_files(tmp_path):
    teams = [f'Club{i}' for i in range(20)]
    fixtures = _season_fixtures(teams)
    results = _top_results(fixtures, 50)
    data_path = tmp_path / 'matches.csv'
    schedule_path = tmp_path / 'fixtures.csv'
    results.to_csv(data_path, index=False)
    fixtures.to_csv(schedule_path, index=False)
    newest = pd.to_datetime(results['match_date']).max()
    assert pipeline_checks.run_checks(str(data_path), str(schedule_path), newest + pd.Timedelta(days=2)) == []
    assert pipeline_checks.run_checks(str(data_path), str(schedule_path), newest + pd.Timedelta(days=20)) != []
    assert pipeline_checks.run_checks(str(data_path), str(tmp_path / 'none.csv'), newest + pd.Timedelta(days=2)) != []


def _division_rows(season, division, count):
    return pd.DataFrame({'season': [season] * count, 'division': [division] * count})


def test_update_fails_when_the_source_returns_fewer_matches_than_on_file(tmp_path, monkeypatch):
    path = tmp_path / 'matches.csv'
    existing = pd.concat([_division_rows(2026, 'Premier League', 70), _division_rows(2026, 'Championship', 100)])
    existing.to_csv(path, index=False)
    before = path.read_bytes()
    fresh = _division_rows(2026, 'Championship', 110)
    monkeypatch.setattr(update_data, 'fetch_season', lambda season, quiet=False: (fresh, []))
    assert update_data.update_dataset(str(path), 2026) == update_data.STATUS_SOURCE_ERROR
    assert path.read_bytes() == before


def test_update_fails_when_a_division_is_unreachable(tmp_path, monkeypatch):
    path = tmp_path / 'matches.csv'
    _division_rows(2026, 'Premier League', 70).to_csv(path, index=False)
    monkeypatch.setattr(update_data, 'fetch_season', lambda season, quiet=False: (None, ['E0']))
    assert update_data.update_dataset(str(path), 2026) == update_data.STATUS_SOURCE_ERROR


def test_divisions_losing_matches_ignores_growth_and_other_seasons():
    existing = pd.concat([_division_rows(2026, 'Premier League', 70), _division_rows(2025, 'Championship', 552)])
    fresh = _division_rows(2026, 'Premier League', 80)
    assert update_data.divisions_losing_matches(existing, fresh, 2026) == []


def test_fixture_download_failure_keeps_saved_copy_with_a_warning(tmp_path, monkeypatch, capsys):
    teams = [f'Club{i}' for i in range(20)]
    path = tmp_path / 'fixtures.csv'
    _season_fixtures(teams).to_csv(path, index=False)
    before = path.read_bytes()
    monkeypatch.setattr(schedule, 'fetch_schedule', lambda season: None)
    assert schedule.update_schedule(2026, str(path)) is False
    assert '::warning::' in capsys.readouterr().out
    assert path.read_bytes() == before


def _division_season(season, tier, division, clubs, date):
    pairs = list(zip(clubs[0::2], clubs[1::2]))
    return pd.DataFrame({'season': season, 'tier': tier, 'division': division, 'match_date': date,
                         'home_team_name': [h for h, _ in pairs], 'away_team_name': [a for _, a in pairs]})


def _rollover_history(started_below=True):
    top = [f'Club{i}' for i in range(20)]
    second = [f'Champ{i}' for i in range(24)]
    frames = [_division_season(2026, 1, 'Premier League', top, '2027-05-20'),
              _division_season(2026, 2, 'Championship', second, '2027-05-01')]
    if started_below:
        staying_down = top[17:] + second[3:]
        frames.append(_division_season(2027, 2, 'Championship', staying_down, '2027-08-07'))
    return pd.concat(frames, ignore_index=True), top[:17] + second[:3]


def test_health_check_passes_when_the_new_fixture_list_matches_the_inferred_clubs():
    history, clubs = _rollover_history()
    fixtures = _season_fixtures(clubs, season=2027, start='2027-08-07')
    assert pipeline_checks.expected_clubs(history, 2027) == set(clubs)
    assert pipeline_checks.fixture_list_problems(fixtures, history, 2027) == []


def test_health_check_fails_before_kick_off_when_a_promoted_club_is_misspelled():
    history, clubs = _rollover_history()
    fixtures = _season_fixtures(clubs, season=2027, start='2027-08-07').replace({'Champ2': 'Champ Two FC'})
    problems = pipeline_checks.fixture_list_problems(fixtures, history, 2027)
    assert any('Champ2' in problem and 'Champ Two FC' in problem for problem in problems)


def test_health_check_cannot_infer_clubs_before_the_lower_divisions_start():
    history, clubs = _rollover_history(started_below=False)
    fixtures = _season_fixtures(clubs, season=2027, start='2027-08-07').replace({'Champ2': 'Champ Two FC'})
    assert pipeline_checks.expected_clubs(history, 2027) is None
    assert pipeline_checks.fixture_list_problems(fixtures, history, 2027) == []


def test_health_check_fails_when_the_fixture_list_has_last_seasons_clubs():
    history, clubs = _rollover_history()
    old_clubs = [f'Club{i}' for i in range(20)]
    fixtures = _season_fixtures(old_clubs, season=2027, start='2027-08-07')
    problems = pipeline_checks.fixture_list_problems(fixtures, history, 2027)
    assert any('Champ0' in problem and 'Club19' in problem for problem in problems)


def _elo_model(engineered):
    train = main.training_rows(engineered[engineered['season'] < int(engineered['season'].max())])
    model = models.ScaledLogisticModel(C=main.MODEL_C)
    return model.fit(train[features.FEATURE_COLUMNS], train['result'])


def _projection_inputs(engineered):
    season = int(engineered['season'].max())
    top = engineered[(engineered['division'] == 'Premier League') & (engineered['season'] == season - 1)]
    teams = sorted(set(top['home_team_name']))
    history = engineered[engineered['season'] < season]
    _, ratings = features.compute_elo(history)
    return history, season - 1, teams, ratings


def test_zero_elo_sigma_reproduces_the_unperturbed_projection(engineered):
    model = _elo_model(engineered)
    history, season, teams, ratings = _projection_inputs(engineered)
    default = simulate.run_simulations(model, history, season, teams, ratings, n_future_seasons=1,
                                       n_simulations=40, project_current=False, seed=42)
    zero = simulate.run_simulations(model, history, season, teams, ratings, n_future_seasons=1,
                                    n_simulations=40, project_current=False, seed=42, elo_sigma=0.0)
    perturbed = simulate.run_simulations(model, history, season, teams, ratings, n_future_seasons=1,
                                         n_simulations=40, project_current=False, seed=42, elo_sigma=60.0)
    for key in simulate.TABLE_KEYS:
        np.testing.assert_array_equal(default['tables'][season + 1][key], zero['tables'][season + 1][key])
    assert not np.array_equal(default['tables'][season + 1]['Points'], perturbed['tables'][season + 1]['Points'])
    assert main.SIMULATION_ELO_SIGMA == 0.0


def test_strength_perturbation_is_one_draw_per_club_and_simulation():
    state = {'elo': np.tile(np.array([1500.0, 1600.0, 1400.0]), (2000, 1))}
    perturbed = simulate.perturb_strength({'elo': state['elo'].copy()}, 30.0, 42)
    noise = perturbed['elo'] - state['elo']
    assert noise.shape == (2000, 3)
    assert noise.std() == pytest.approx(30.0, rel=0.05)
    assert simulate.perturb_strength(state, 0.0, 42)['elo'] is state['elo']


def test_draw_calibrated_probabilities_sum_to_one(engineered):
    model = _elo_model(engineered)
    rows = engineered[engineered['season'] == int(engineered['season'].max())][features.FEATURE_COLUMNS].head(50)
    for factor in [0.8, 1.0, 1.1, 1.3]:
        proba = models.DrawCalibratedModel(model, factor).predict_proba(rows)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert (proba >= 0).all()
    np.testing.assert_allclose(models.DrawCalibratedModel(model, 1.0).predict_proba(rows), model.predict_proba(rows))
    draw = list(model.classes_).index('draw')
    raised = models.DrawCalibratedModel(model, 1.2).predict_proba(rows)[:, draw]
    assert (raised > model.predict_proba(rows)[:, draw]).all()


def _held_out_season(draw_rate, n=400, seed=0):
    rng = np.random.default_rng(seed)
    proba = np.tile([0.3, 0.25, 0.45], (n, 1))
    codes = rng.choice(3, size=n, p=[(1 - draw_rate) * 0.4, draw_rate, (1 - draw_rate) * 0.6])
    results = pd.DataFrame({'result': [simulate.OUTCOME_ORDER[c] for c in codes]})
    return proba, results


def test_draw_calibration_is_fitted_without_the_evaluated_season():
    held_out = {2022: _held_out_season(0.25, seed=1), 2023: _held_out_season(0.25, seed=2), 2024: _held_out_season(0.45, seed=3)}
    factor = main.draw_factor_before(held_out, 2024)
    changed = dict(held_out)
    changed[2024] = _held_out_season(0.05, seed=4)
    assert main.draw_factor_before(changed, 2024) == factor
    assert main.draw_factor_before(held_out, 2025) > factor
    assert main.draw_factor_before(held_out, 2022) == 1.0


def _live_log_and_results():
    fixtures = [('A', 'B', '2026-10-10 14:00', 6, (0.6, 0.25, 0.15), (2, 0), (1.5, 4.0, 6.0)),
                ('C', 'D', '2026-10-11 14:00', 6, (0.3, 0.3, 0.4), (1, 1), (2.5, 3.2, 2.9)),
                ('A', 'C', '2026-10-17 14:00', 7, (0.5, 0.3, 0.2), (0, 1), (2.0, 3.5, 3.8)),
                ('B', 'D', '2026-10-18 14:00', 7, (0.2, 0.3, 0.5), (0, 2), (4.0, 3.6, 1.9))]
    log = pd.DataFrame([{'predicted_on': '2026-10-06', 'season': 2026, 'kickoff_utc': k, 'home_team_name': h, 'away_team_name': a,
                         'p_home': p[0], 'p_draw': p[1], 'p_away': p[2]} for h, a, k, _, p, _, _ in fixtures])
    results = pd.DataFrame([{'division': 'Premier League', 'season': 2026, 'home_team_name': h, 'away_team_name': a,
                             'home_team_score': s[0], 'away_team_score': s[1],
                             'result': update_data.result_of(s[0], s[1]),
                             'odds_home': o[0], 'odds_draw': o[1], 'odds_away': o[2]} for h, a, _, _, _, s, o in fixtures])
    schedule = pd.DataFrame([{'season': 2026, 'round': r, 'kickoff_utc': k, 'home_team_name': h, 'away_team_name': a}
                             for h, a, k, r, _, _, _ in fixtures])
    return log, results, schedule


def test_live_match_records_match_hand_calculation():
    log, results, schedule = _live_log_and_results()
    records = insights.live_match_records(log, results, schedule)
    assert [r['round'] for r in records] == [6, 6, 7, 7]
    assert [r['model_pick'] for r in records] == [2, 0, 2, 0]
    assert [r['result'] for r in records] == [2, 1, 0, 0]
    assert [r['model_correct'] for r in records] == [True, False, False, True]
    implied = 1 / np.array([2.9, 3.2, 2.5])
    assert records[1]['book_p'] == pytest.approx(list(implied / implied.sum()))
    assert records[1]['book_pick'] == 2 and records[1]['book_correct'] is False
    assert records[0]['score'] == '2-0'


def test_cumulative_track_record_ends_at_the_overall_score():
    log, results, schedule = _live_log_and_results()
    records = insights.live_match_records(log, results, schedule)
    cumulative = insights.cumulative_track_record(records)
    overall = insights.score_prediction_log(log, results)
    assert [row['round'] for row in cumulative] == [6, 7]
    assert [row['matches'] for row in cumulative] == [2, 4]
    assert cumulative[0]['log_loss'] == pytest.approx(-(np.log(0.6) + np.log(0.3)) / 2)
    assert cumulative[-1]['log_loss'] == pytest.approx(overall['log_loss'])
    assert cumulative[-1]['accuracy'] == pytest.approx(overall['accuracy'])
    assert cumulative[-1]['book_log_loss'] == pytest.approx(overall['book_log_loss'])
    assert cumulative[-1]['book_accuracy'] == pytest.approx(overall['book_accuracy'])


def test_track_record_says_plainly_when_bookmakers_lead():
    behind = {'matches': 30, 'accuracy': 0.5, 'log_loss': 1.004, 'first': '2026-10-06', 'book_accuracy': 0.5, 'book_log_loss': 0.951}
    ahead = dict(behind, log_loss=0.90)
    assert insights.live_leader(behind) == 'bookmakers'
    assert insights.live_leader(ahead) == 'model'
    assert 'Bookmakers are ahead' in dashboard.track_record_verdict(behind)
    assert 'model is ahead' in dashboard.track_record_verdict(ahead)
    assert 'Bookmakers are ahead' not in dashboard.track_record_verdict(ahead)


def test_track_record_section_renders_without_javascript():
    log, results, schedule = _live_log_and_results()
    records = insights.live_match_records(log, results, schedule)
    live = insights.score_prediction_log(log, results)
    section = dashboard.track_record_section(live, records, insights.cumulative_track_record(records), recent_rounds=1)
    assert '<script' not in section.lower()
    assert 'accuracy.html#track-record' in section
    assert section.count('<tr>') == 1 + 2
    assert '<svg' in section
    full = dashboard.track_record_section(live, records, insights.cumulative_track_record(records), recent_rounds=0)
    assert full.count('<tr>') == 1 + 4


def _scenario_results(n_sims=400, hit_share=0.5):
    teams = [f'T{i}' for i in range(20)]
    fixtures = [('T0', 'T1'), ('T2', 'T0'), ('T0', 'T3'), ('T4', 'T0'), ('T0', 'T5'), ('T6', 'T0'), ('T7', 'T8')]
    hit = np.arange(n_sims) < int(n_sims * hit_share)
    outcomes = np.zeros((n_sims, len(fixtures)), dtype=np.int8)
    for index, (home, away) in enumerate(fixtures[:-1]):
        team_won = np.where(hit, True, False)
        outcomes[:, index] = np.where(team_won, 2 if home == 'T0' else 0, 0 if home == 'T0' else 2)
    outcomes[:, -1] = 1
    rng = np.random.default_rng(5)
    points = rng.integers(20, 80, size=(n_sims, 20))
    table = {'Points': points}
    positions = np.tile(np.arange(1, 21), (n_sims, 1))
    positions[:, 0] = np.where(hit, 10, 19)
    return {'tables': {2026: table}, 'teams': teams, 'fixtures': fixtures, 'outcomes': outcomes}, positions, hit


def test_simulated_fixture_probabilities_are_outcome_frequencies():
    results = {'fixtures': [('A', 'B'), ('C', 'D')],
               'outcomes': np.array([[2, 1], [2, 0], [0, 1], [1, 1]], dtype=np.int8)}
    probabilities = insights.simulated_fixture_probabilities(results)
    assert probabilities[('A', 'B')] == pytest.approx([0.25, 0.25, 0.5])
    assert probabilities[('C', 'D')] == pytest.approx([0.25, 0.75, 0.0])
    for value in probabilities.values():
        assert value.sum() == pytest.approx(1.0)


def test_club_scenarios_points_line_matches_hand_calculation():
    results, positions, hit = _scenario_results()
    scenarios = insights.club_scenarios(results, 2026, 'T0', positions, current_points=12, min_samples=50)
    stay_up = scenarios[0]
    assert stay_up['label'] == 'stay up' and stay_up['status'] == 'open'
    assert stay_up['probability'] == pytest.approx(hit.mean())
    others = np.delete(results['tables'][2026]['Points'], 0, axis=1)
    line = np.sort(others, axis=1)[:, 2]
    assert stay_up['line_median'] == pytest.approx(np.median(line))
    assert stay_up['line_p90'] == pytest.approx(np.percentile(line, 90))
    assert stay_up['needed_median'] == pytest.approx(max(0.0, np.median(line) + 1 - 12))
    assert stay_up['games'] == 6


def test_club_scenarios_record_counts_only_successful_simulations():
    results, positions, hit = _scenario_results()
    stay_up = insights.club_scenarios(results, 2026, 'T0', positions, current_points=12, min_samples=50)[0]
    assert stay_up['record'] == (6, 0, 0)
    flipped, positions_flipped, _ = _scenario_results(hit_share=0.25)
    assert insights.club_scenarios(flipped, 2026, 'T0', positions_flipped, current_points=12, min_samples=50)[0]['record'] == (6, 0, 0)
    assert 'record' not in insights.club_scenarios(results, 2026, 'T0', positions, current_points=12, min_samples=1000)[0]


def test_club_scenarios_key_fixtures_are_ranked_and_near_term():
    results, positions, hit = _scenario_results()
    stay_up = insights.club_scenarios(results, 2026, 'T0', positions, current_points=12, min_samples=50)[0]
    key = stay_up['key_fixtures']
    assert len(key) == insights.KEY_FIXTURES
    allowed = set(results['fixtures'][:insights.KEY_FIXTURE_HORIZON])
    assert all((item['home'], item['away']) in allowed for item in key)
    assert [item['swing'] for item in key] == sorted([item['swing'] for item in key], reverse=True)
    assert all(item['win'] == 1.0 and item['lose'] == 0.0 and item['draw'] is None for item in key)


def test_club_scenarios_skip_targets_outside_the_open_range():
    results, positions, _ = _scenario_results()
    scenarios = {entry['label']: entry for entry in
                 insights.club_scenarios(results, 2026, 'T0', positions, current_points=12, min_samples=50)}
    assert scenarios['win the title']['status'] == 'out of reach'
    assert scenarios['finish top four']['status'] == 'out of reach'
    assert 'line_median' not in scenarios['win the title']
    certain = positions.copy()
    certain[:, 0] = 1
    title = insights.club_scenarios(results, 2026, 'T0', certain, current_points=12, min_samples=50)[2]
    assert title['status'] == 'all but certain'


def test_club_page_shows_scenarios_without_javascript():
    results, positions, _ = _scenario_results()
    scenarios = insights.club_scenarios(results, 2026, 'T0', positions, current_points=12, min_samples=50)
    record = {'Points': 45.0, 'TitleProb': 0.0, 'Top4Prob': 0.0, 'RelegationProb': 0.5}
    page = site_builder.build_club_page('T0', record, None, {'scenarios': scenarios, 'remaining': []}, None, 2026)
    assert 'What they need' in page and 'To stay up' in page
    assert '<script' not in page.lower()


def test_club_scenarios_ignore_fixtures_beyond_the_horizon():
    results, positions, hit = _scenario_results()
    rng = np.random.default_rng(9)
    n_sims = len(hit)
    for index in range(5):
        home, _ = results['fixtures'][index]
        team_won = rng.random(n_sims) < 0.5
        results['outcomes'][:, index] = np.where(team_won, 2 if home == 'T0' else 0, 0 if home == 'T0' else 2)
    stay_up = insights.club_scenarios(results, 2026, 'T0', positions, current_points=12, min_samples=50)[0]
    assert all(item['swing'] < 1.0 for item in stay_up['key_fixtures'])
    assert ('T6', 'T0') not in {(item['home'], item['away']) for item in stay_up['key_fixtures']}


def test_log_loss_gap_matches_hand_calculation():
    log, results, schedule = _live_log_and_results()
    records = insights.live_match_records(log, results, schedule)
    gap = insights.log_loss_gap(records)
    diffs = np.array([-np.log(r['p'][r['result']]) + np.log(r['book_p'][r['result']]) for r in records])
    assert gap['matches'] == 4
    assert gap['gap'] == pytest.approx(diffs.mean())
    assert gap['margin'] == pytest.approx(1.96 * diffs.std(ddof=1) / 2)
    assert gap['firm'] == (abs(diffs.mean()) > 1.96 * diffs.std(ddof=1) / 2)


def test_track_record_flags_a_sample_too_small_for_a_verdict():
    live = {'matches': 30, 'accuracy': 0.5, 'log_loss': 1.004, 'first': '2026-10-06', 'book_accuracy': 0.5, 'book_log_loss': 0.951}
    noisy = {'matches': 30, 'gap': 0.053, 'margin': 0.058, 'firm': False}
    clear = {'matches': 300, 'gap': 0.053, 'margin': 0.018, 'firm': True}
    assert 'Sample too small for a firm conclusion' in dashboard.track_record_verdict(live, noisy)
    assert 'Sample too small' not in dashboard.track_record_verdict(live, clear)
    assert 'Bookmakers are ahead' in dashboard.track_record_verdict(live, noisy)


def test_track_record_table_keeps_who_was_right_on_phones():
    log, results, schedule = _live_log_and_results()
    table = dashboard.track_record_table(insights.live_match_records(log, results, schedule))
    import re
    header = table.split('</thead>')[0]
    cells = re.findall(r'<th([^>]*)>([^<]*)</th>', header)
    labels = [label for attributes, label in cells if 'hide' not in attributes]
    assert labels == ['Rd', 'Match', 'Result', 'Model right', 'Book right']


def test_finish_summary_reads_the_position_distribution():
    positions = [0.0] * 8 + [0.1, 0.3, 0.25, 0.15, 0.1, 0.05, 0.05] + [0.0] * 5
    assert site_builder.finish_summary(positions) == (
        'Most likely finish: 10th (30% of simulations). Finishes between 9th and 13th in at least 8 of 10 simulations.')
    assert site_builder.finish_summary([0.96, 0.04] + [0.0] * 18).startswith('Most likely finish: 1st (96%')
    assert site_builder.finish_summary([]) == ''


def _remaining_fixture_rows(page):
    if '<h2>Remaining fixtures</h2>' not in page:
        return []
    section = page.split('<h2>Remaining fixtures</h2>', 1)[1].split('</table>', 1)[0]
    body = section.split('<tbody>', 1)[1]
    return [row for row in body.split('<tr>')[1:]]


@pytest.mark.parametrize('site', [('docs',), ('docs', 'serie-a'), ('docs', 'laliga'), ('docs', 'bundesliga'), ('docs', 'ligue-1')])
@pytest.mark.saved_data
def test_generated_club_pages_have_scenarios_and_fixture_probabilities(site):
    import glob
    import re
    pages = sorted(p for p in glob.glob(os.path.join(ROOT, *site, 'clubs', '*.html')) if not p.endswith('index.html'))
    if not pages:
        pytest.skip('site not generated yet')
    in_progress = 0
    for path in pages:
        page = open(path, encoding='utf-8').read()
        assert 'How to read this' in page, path
        rows = _remaining_fixture_rows(page)
        if not rows:
            continue
        in_progress += 1
        assert 'What they need' in page, path
        assert 'Most likely finish' in page, path
        for row in rows:
            values = [int(v) for v in re.findall(r'<td>(\d+)%</td>', row)]
            assert len(values) == 3, (path, row[:120])
            assert 97 <= sum(values) <= 103, (path, values)
    if in_progress == 0:
        pytest.skip('no remaining fixtures in the generated site (season over or not started)')


def test_track_record_keeps_seasons_apart():
    log, results, schedule = _live_log_and_results()
    later = log.copy()
    later['season'] = 2027
    later['kickoff_utc'] = later['kickoff_utc'].str.replace('2026', '2027')
    later_results = results.copy()
    later_results['season'] = 2027
    later_schedule = schedule.copy()
    later_schedule['season'] = 2027
    records = insights.live_match_records(pd.concat([log, later]), pd.concat([results, later_results]),
                                          pd.concat([schedule, later_schedule]))
    cumulative = insights.cumulative_track_record(records)
    assert [(row['season'], row['round']) for row in cumulative] == [(2026, 6), (2026, 7), (2027, 6), (2027, 7)]
    assert [row['matches'] for row in cumulative] == [2, 4, 6, 8]
    section = dashboard.track_record_section(insights.score_prediction_log(pd.concat([log, later]), pd.concat([results, later_results])),
                                             records, cumulative, recent_rounds=1)
    assert section.count('<tr>') == 1 + 2
    assert '27 R7' in section


def test_heatmap_text_meets_contrast_across_the_ramp():
    shades = [dashboard.readable_alpha(step / 100) for step in range(0, 101)]
    for step, alpha in enumerate(shades):
        assert dashboard.heat_contrast(alpha) >= 4.5, (step, alpha)
        assert abs(alpha - step / 100) <= 0.051, (step, alpha)
    assert shades == sorted(shades)
    assert shades[0] == 0.0 and shades[-1] == 1.0


def test_heatmap_cells_carry_their_text_colour():
    projection = pd.DataFrame({'Season': [2026, 2026], 'Team': ['A', 'B'], 'Rank': [1, 2]})
    positions = pd.DataFrame({'Team': ['A', 'B'], '1': [0.9, 0.02], '2': [0.1, 0.5]})
    html_out = dashboard.position_heatmap(positions, projection, 2026)
    cells = re.findall(r'<td style="background:rgba\(74,222,128,[0-9.]+\);color:(#[0-9a-f]{6})">', html_out)
    assert len(cells) == 4
    assert set(cells) <= {'#e8eaee', '#0f1115'}
    assert '#0f1115' in cells


def _log_schedule(rows):
    frame = pd.DataFrame(rows, columns=['round', 'kickoff_utc', 'home_team_name', 'away_team_name'])
    frame['kickoff_utc'] = pd.to_datetime(frame['kickoff_utc'], utc=True)
    return frame


def _no_results():
    return pd.DataFrame(columns=['home_team_name', 'away_team_name'])


def test_fixtures_to_log_covers_the_midweek_round_before_the_next_run():
    plan = _log_schedule([(12, '2026-11-28 15:00', 'A', 'B'), (13, '2026-12-01 20:00', 'C', 'D'),
                          (13, '2026-12-02 19:30', 'E', 'F'), (15, '2026-12-12 15:00', 'G', 'H')])
    friday = pd.Timestamp('2026-11-27 23:00', tz='UTC')
    assert [row[1] for row in insights.upcoming_fixtures(plan, _no_results(), friday)] == ['A']
    assert [row[1] for row in insights.fixtures_to_log(plan, _no_results(), friday)] == ['A', 'C', 'E']


def test_fixtures_to_log_keeps_the_next_round_through_a_long_break():
    plan = _log_schedule([(8, '2026-11-21 15:00', 'A', 'B'), (9, '2026-11-28 15:00', 'C', 'D')])
    early = pd.Timestamp('2026-11-01 13:00', tz='UTC')
    assert [row[1] for row in insights.fixtures_to_log(plan, _no_results(), early)] == ['A']


def test_fixtures_to_log_skips_played_and_started_matches():
    plan = _log_schedule([(12, '2026-11-28 15:00', 'A', 'B'), (12, '2026-11-29 15:00', 'C', 'D'),
                          (12, '2026-11-30 20:00', 'E', 'F')])
    played = pd.DataFrame({'home_team_name': ['C'], 'away_team_name': ['D']})
    now = pd.Timestamp('2026-11-28 18:00', tz='UTC')
    assert [row[1] for row in insights.fixtures_to_log(plan, played, now)] == ['E']
    assert insights.fixtures_to_log(plan, played, pd.Timestamp('2026-12-05', tz='UTC')) == []
    assert insights.fixtures_to_log(None, played, now) == []


@pytest.mark.saved_data
def test_twice_weekly_late_runs_log_every_fixture_in_the_saved_list():
    fixtures = pd.read_csv(os.path.join(ROOT, 'data', 'fixtures.csv'))
    fixtures = fixtures[fixtures['season'] == fixtures['season'].max()].copy()
    fixtures['kickoff_utc'] = pd.to_datetime(fixtures['kickoff_utc'], utc=True)
    days = pd.date_range(fixtures['kickoff_utc'].min().normalize() - pd.Timedelta(days=8),
                         fixtures['kickoff_utc'].max().normalize())
    logged = set()
    for day in days:
        if day.weekday() not in (1, 4):
            continue
        run = day + pd.Timedelta(hours=23)
        played = fixtures[fixtures['kickoff_utc'] < run - pd.Timedelta(hours=2)]
        logged |= {(home, away) for _, home, away, _ in insights.fixtures_to_log(fixtures, played, run)}
    assert set(zip(fixtures['home_team_name'], fixtures['away_team_name'])) - logged == set()


def test_default_league_is_the_premier_league_with_unchanged_paths():
    assert leagues.LEAGUE['key'] == 'premier-league'
    assert update_data.DATA_PATH == 'data/matches.csv'
    assert schedule.SCHEDULE_PATH == 'data/fixtures.csv'
    assert main.DOCS_DIR == 'docs'
    assert main.PRED_TABLE_PATH == 'predictions/epl_season_projection.csv'
    assert insights.PREDICTION_LOG_PATH == 'predictions/match_predictions.csv'
    assert schedule.SCHEDULE_URL.endswith('/epl-{season}')


def test_serie_a_settings_use_their_own_paths_and_pages():
    import subprocess
    script = ("import main, schedule, update_data, insights, dashboard;"
              "print(update_data.DATA_PATH, schedule.SCHEDULE_PATH, main.DOCS_DIR, insights.PREDICTION_LOG_PATH, sep='|');"
              "print(schedule.SCHEDULE_URL, dashboard.SITE_URL, main.TOP_DIVISION, schedule.schedule_name('Internazionale'), sep='|');"
              "print(dashboard.nav_bar('index.html'))")
    out = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True, check=True,
                         env=dict(os.environ, EPLCAST_LEAGUE='serie-a')).stdout.splitlines()
    assert out[0] == 'data/serie-a/matches.csv|data/serie-a/fixtures.csv|docs/serie-a|predictions/serie-a/match_predictions.csv'
    assert out[1].split('|')[0].endswith('/serie-a-{season}')
    assert out[1].split('|')[1:] == ['https://hle0110.github.io/EPLcast/serie-a/', 'Serie A', 'Inter']
    assert 'href="../index.html">Premier League</a>' in out[2]


def test_unknown_league_stops_the_run(monkeypatch):
    monkeypatch.setenv(leagues.LEAGUE_VARIABLE, 'nowhere')
    with pytest.raises(SystemExit):
        leagues.active_league()


def test_premier_league_pages_link_to_serie_a():
    assert 'href="serie-a/index.html">Serie A</a>' in dashboard.nav_bar('index.html')
    assert 'href="../serie-a/index.html">Serie A</a>' in dashboard.nav_bar('clubs/index.html', '../')


def test_source_files_that_are_not_utf8_are_still_read(monkeypatch):
    calls = []

    def fake_read(url, encoding=None):
        calls.append(encoding)
        if encoding is None:
            raise UnicodeDecodeError('utf-8', b'\xa0', 0, 1, 'invalid start byte')
        return pd.DataFrame({'HomeTeam': ['A']})

    monkeypatch.setattr(update_data.pd, 'read_csv', fake_read)
    assert list(update_data.read_source('x')['HomeTeam']) == ['A']
    assert calls == [None, 'latin-1']


def _mini_results(rows):
    return pd.DataFrame(rows, columns=['home_team_name', 'away_team_name', 'home_team_score', 'away_team_score'])


def _ranked(rows, teams, head_to_head='italy'):
    return list(main.actual_table(_mini_results(rows), teams, head_to_head=head_to_head)['Team'])


def test_head_to_head_beats_goal_difference_once_both_games_are_played():
    rows = [('A', 'B', 1, 0), ('B', 'A', 0, 0), ('B', 'C', 9, 0), ('C', 'A', 1, 0)]
    assert _ranked(rows, ['A', 'B', 'C'], head_to_head=False)[:2] == ['B', 'A']
    assert _ranked(rows, ['A', 'B', 'C'])[:2] == ['A', 'B']


def test_goal_difference_ranks_clubs_until_both_games_are_played():
    rows = [('A', 'B', 1, 0), ('B', 'C', 9, 0), ('C', 'A', 0, 0), ('C', 'B', 0, 0), ('A', 'C', 0, 1)]
    table = main.actual_table(_mini_results(rows), ['A', 'B', 'C'], head_to_head='italy')
    level = table[table['Team'].isin(['A', 'B'])]
    assert level['Points'].nunique() == 1
    assert list(level['Team']) == ['B', 'A']


def test_three_way_tie_uses_the_mini_table_of_all_tied_clubs():
    teams = ['A', 'B', 'C', 'D']
    rows = [('A', 'B', 2, 0), ('B', 'A', 1, 0), ('B', 'C', 3, 0), ('C', 'B', 1, 0), ('C', 'A', 1, 0), ('A', 'C', 4, 0)]
    assert _ranked(rows, teams) == ['A', 'B', 'C', 'D']


def _level_table(n_sims=3):
    n = 20
    points = np.tile(np.arange(n, 0, -1) * 3, (n_sims, 1))
    points[:, 1] = points[:, 0]
    points[:, 17] = points[:, 16]
    zeros = np.zeros((n_sims, n), dtype=int)
    table = {key: zeros.copy() for key in simulate.TABLE_KEYS}
    table['Points'] = points
    table['GoalsFor'] = np.tile(np.arange(n, 0, -1), (n_sims, 1))
    for key in simulate.HEAD_TO_HEAD_KEYS:
        table[key] = np.zeros((n_sims, n, n), dtype=int)
    return table


def test_playoff_result_swaps_only_the_level_places():
    table = _level_table()
    before = simulate.finishing_positions(table)
    table['TitleSwap'] = np.array([True, False, False])
    table['SafetySwap'] = np.array([False, True, False])
    after = simulate.finishing_positions(table)
    assert list(before[0, :2]) == [1, 2] and list(after[0, :2]) == [2, 1]
    assert list(before[1, 16:18]) == [17, 18] and list(after[1, 16:18]) == [18, 17]
    assert (after[2] == before[2]).all()
    assert all(sorted(row) == list(range(1, 21)) for row in after)


class _AwayAlwaysWins:
    classes_ = np.array(['away team win', 'draw', 'home team win'])

    def predict_proba(self, frame):
        return np.tile([1.0, 0.0, 0.0], (len(frame), 1))


class _HomeAlwaysWins(_AwayAlwaysWins):
    def predict_proba(self, frame):
        return np.tile([0.0, 0.0, 1.0], (len(frame), 1))


def test_playoffs_are_decided_by_the_match_model(monkeypatch):
    monkeypatch.setattr(simulate, 'fixture_features', lambda state, sims, home, away, prev: pd.DataFrame({'n': home}))
    rng = np.random.default_rng(1)
    lost = simulate.decide_playoffs(_AwayAlwaysWins(), None, None, _level_table(), rng)
    assert lost['TitleSwap'].all()
    won = simulate.decide_playoffs(_HomeAlwaysWins(), None, None, _level_table(), rng)
    assert not won['TitleSwap'].any()
    untied = _level_table()
    untied['Points'][:, 1] -= 1
    assert not simulate.decide_playoffs(_AwayAlwaysWins(), None, None, untied, rng)['TitleSwap'].any()


def test_head_to_head_simulation_records_every_meeting(engineered):
    season = int(engineered['season'].max())
    top = engineered[(engineered['division'] == 'Premier League') & (engineered['season'] == season - 1)]
    teams = sorted(set(top['home_team_name']))
    history = engineered[engineered['season'] < season]
    _, ratings = features.compute_elo(history)
    results = simulate.run_simulations(_FixedModel(), history, season - 1, teams, ratings, n_future_seasons=1,
                                       n_simulations=40, project_current=True, head_to_head='italy')
    for table in results['tables'].values():
        assert (table['MutualPlayed'].sum(axis=2) == 38).all()
        assert (table['MutualPoints'].sum(axis=2) == table['Points']).all()
        assert (table['MutualGoalDiff'].sum(axis=2) == table['GoalsFor'] - table['GoalsAgainst']).all()
    summary = simulate.summarize_simulations(results, teams)
    for _, group in summary.groupby('Season'):
        assert group['TitleProb'].sum() == pytest.approx(1.0)
        assert group['RelegationProb'].sum() == pytest.approx(3.0)


@pytest.mark.parametrize('folder, top', [('serie-a', 'Serie A'), ('laliga', 'La Liga'), ('bundesliga', 'Bundesliga'), ('ligue-1', 'Ligue 1')])
@pytest.mark.saved_data
def test_saved_league_fixture_list_is_complete_and_matches_the_results(folder, top):
    base = os.path.join(ROOT, 'data', folder)
    if not os.path.exists(os.path.join(base, 'fixtures.csv')):
        pytest.skip('league data not downloaded yet')
    fixtures = pd.read_csv(os.path.join(base, 'fixtures.csv'))
    results = pd.read_csv(os.path.join(base, 'matches.csv'), low_memory=False)
    season = int(results['season'].max())
    current = fixtures[fixtures['season'] == season]
    assert schedule.schedule_problems(current, leagues.LEAGUES[folder]['teams']) == []
    played = results[(results['division'] == top) & (results['season'] == season)]
    listed = set(current['home_team_name']) | set(current['away_team_name'])
    assert set(played['home_team_name']) | set(played['away_team_name']) <= listed


def test_two_clubs_level_in_spain_are_split_by_their_meetings_first():
    rows = [('A', 'B', 1, 0), ('B', 'A', 0, 0), ('B', 'C', 9, 0), ('C', 'A', 1, 0)]
    assert _ranked(rows, ['A', 'B', 'C'], head_to_head=False)[:2] == ['B', 'A']
    assert _ranked(rows, ['A', 'B', 'C'], head_to_head='spain')[:2] == ['A', 'B']


def _three_level_clubs():
    rows = [('A', 'B', 3, 0), ('B', 'A', 1, 0), ('A', 'C', 0, 1), ('C', 'A', 0, 2),
            ('B', 'C', 1, 0), ('C', 'B', 4, 0), ('A', 'D', 0, 0), ('B', 'D', 0, 0), ('C', 'D', 0, 0)]
    return rows, ['A', 'B', 'C', 'D']


def test_spain_splits_three_level_clubs_by_goal_difference_in_their_meetings():
    rows, teams = _three_level_clubs()
    table = main.actual_table(_mini_results(rows), teams, head_to_head='spain')
    assert table['Points'].tolist() == [7, 7, 7, 3]
    assert table['Team'].tolist() == ['A', 'C', 'B', 'D']


def test_restart_rule_differs_from_a_single_mini_table():
    teams = [f'T{i}' for i in range(20)]
    points = np.array([[10, 10, 10] + list(range(9, -8, -1))])
    table = {key: np.zeros((1, 20), dtype=int) for key in simulate.TABLE_KEYS}
    table['Points'] = points
    table['GoalsFor'] = np.array([[5, 9, 1] + [0] * 17])
    for key in simulate.HEAD_TO_HEAD_KEYS:
        table[key] = np.zeros((1, 20, 20), dtype=int)
    table['MutualPlayed'][0, :3, :3] = 2
    table['MutualPoints'][0, 0, 1:3] = [3, 3]
    table['MutualPoints'][0, 1, [0, 2]] = [3, 3]
    table['MutualPoints'][0, 2, [0, 1]] = [1, 1]
    table['MutualGoalDiff'][0, 1, 0] = -2
    table['MutualGoalDiff'][0, 0, 1] = 2
    table['MutualGoalDiff'][0, 1, 2] = 5
    table['MutualGoalDiff'][0, 2, 1] = -5
    table['Restart'] = True
    restarted = simulate.finishing_positions(table)[0, :3]
    assert list(restarted) == [1, 2, 3]
    table.pop('Restart')
    single = simulate.finishing_positions(table)[0, :3]
    assert list(single) == [2, 1, 3]
    assert len(teams) == 20


def test_spanish_simulation_ranks_every_season_without_playoffs(engineered):
    season = int(engineered['season'].max())
    top = engineered[(engineered['division'] == 'Premier League') & (engineered['season'] == season - 1)]
    teams = sorted(set(top['home_team_name']))
    history = engineered[engineered['season'] < season]
    _, ratings = features.compute_elo(history)
    results = simulate.run_simulations(_FixedModel(), history, season - 1, teams, ratings, n_future_seasons=1,
                                       n_simulations=40, project_current=True, head_to_head='spain')
    for table in results['tables'].values():
        assert table['Restart'] is True and 'TitleSwap' not in table
        positions = simulate.finishing_positions(table)
        assert all(sorted(row) == list(range(1, 21)) for row in positions)
        ordered = np.take_along_axis(table['Points'], np.argsort(positions, axis=1), axis=1)
        assert (np.diff(ordered, axis=1) <= 0).all()


def test_la_liga_settings_map_both_sources_to_one_name():
    league = leagues.LEAGUES['laliga']
    assert league['names']['Ath Bilbao'] == league['aliases']['Athletic Club']
    assert league['names']['Santander'] == league['aliases']['R. Racing Club']
    assert league['names']['Leonesa'] == 'Cultural Leonesa'
    targets = set(league['aliases'].values())
    assert len(targets) == len(league['aliases'])


def test_club_slugs_drop_accents_without_losing_letters():
    assert dashboard.club_slug('Atlético Madrid') == 'atletico-madrid'
    assert dashboard.club_slug('Deportivo La Coruña') == 'deportivo-la-coruna'
    assert dashboard.club_slug('Brighton & Hove Albion') == 'brighton-hove-albion'


def _schedule_with_a_moved_round():
    rows = [(15, '2026-12-05 15:00', 'A', 'B'), (15, '2026-12-06 15:00', 'C', 'D'), (15, '2026-12-07 20:00', 'E', 'F'),
            (23, '2026-12-02 18:00', 'G', 'H'), (23, '2027-02-07 00:00', 'A', 'C'), (23, '2027-02-07 00:00', 'B', 'D'),
            (23, '2027-02-07 00:00', 'E', 'G'), (16, '2026-12-12 15:00', 'F', 'H')]
    return _log_schedule(rows)


def test_a_match_moved_forward_does_not_replace_the_next_round():
    now = pd.Timestamp('2026-12-01 09:00', tz='UTC')
    chosen = insights.upcoming_fixtures(_schedule_with_a_moved_round(), _no_results(), now)
    assert [(row[1], row[3]) for row in chosen] == [('G', 23), ('A', 15), ('C', 15), ('E', 15)]


def test_distant_matches_of_a_moved_round_are_not_logged_early():
    now = pd.Timestamp('2026-12-01 09:00', tz='UTC')
    logged = insights.fixtures_to_log(_schedule_with_a_moved_round(), _no_results(), now)
    assert [row[1] for row in logged] == ['G', 'A', 'C', 'E']


def test_the_season_still_ends_when_only_moved_matches_remain():
    plan = _log_schedule([(1, '2026-08-20 15:00', 'A', 'B'), (1, '2026-08-20 15:00', 'C', 'D'),
                          (1, '2026-08-20 15:00', 'E', 'F'), (1, '2027-05-30 15:00', 'G', 'H')])
    now = pd.Timestamp('2027-05-01', tz='UTC')
    assert [row[1] for row in insights.upcoming_fixtures(plan, _no_results(), now)] == ['G']


def test_matches_page_names_the_main_round_and_marks_moved_games():
    probabilities = np.array([0.3, 0.3, 0.4])
    upcoming = [{'kickoff': pd.Timestamp(when, tz='UTC'), 'home': home, 'away': away, 'round': number, 'p': probabilities, 'stakes': None}
                for when, home, away, number in [('2026-12-02 18:00', 'G', 'H', 23), ('2026-12-05 15:00', 'A', 'B', 15),
                                                 ('2026-12-06 15:00', 'C', 'D', 15)]]
    page = site_builder.build_matches_page({'upcoming': upcoming, 'live_score': None})
    assert '<h1>Round 15</h1>' in page
    assert page.count('Rearranged from round 23') == 1


def test_unconfirmed_kick_off_times_are_not_shown_as_a_time():
    assert site_builder.local_time(pd.Timestamp('2027-02-07 00:00', tz='UTC')) == 'Sun 7 Feb, time TBC'
    assert 'TBC' not in site_builder.local_time(pd.Timestamp('2026-12-05 15:00', tz='UTC'))


def test_track_record_orders_a_moved_match_by_when_it_was_played():
    def record(number, kickoff):
        return {'season': 2026, 'round': number, 'kickoff': kickoff, 'home': 'A', 'away': 'B', 'p': [0.3, 0.3, 0.4],
                'book_p': [0.3, 0.3, 0.4], 'result': 2, 'model_correct': True, 'book_correct': True}
    records = [record(14, '2026-11-28 15:00'), record(23, '2026-12-02 18:00'), record(15, '2026-12-05 15:00')]
    cumulative = insights.cumulative_track_record(records)
    assert [row['round'] for row in cumulative] == [14, 23, 15]
    assert [row['matches'] for row in cumulative] == [1, 2, 3]


def test_relegation_settings_per_league():
    for key in ['premier-league', 'serie-a', 'laliga']:
        assert (leagues.LEAGUES[key]['direct_relegation'], leagues.LEAGUES[key]['playoff']) == (3, False)
    for key in ['bundesliga', 'ligue-1']:
        assert (leagues.LEAGUES[key]['direct_relegation'], leagues.LEAGUES[key]['playoff']) == (2, True)


def _eighteen_club_results(engineered, rule):
    season = int(engineered['season'].max())
    top = engineered[(engineered['division'] == 'Premier League') & (engineered['season'] == season - 1)]
    teams = sorted(set(top['home_team_name']))[:18]
    history = engineered[engineered['season'] < season]
    history = history[~((history['division'] == 'Premier League') & (history['season'] == season - 1))]
    _, ratings = features.compute_elo(history)
    results = simulate.run_simulations(_FixedModel(), history, season - 1, teams, ratings, n_future_seasons=1,
                                       n_simulations=40, project_current=True, head_to_head=rule)
    return results, teams, season


def test_eighteen_club_season_separates_direct_relegation_from_the_playoff(engineered):
    results, teams, _ = _eighteen_club_results(engineered, 'germany')
    summary = simulate.summarize_simulations(results, teams, direct=2, playoff=True)
    for _, group in summary.groupby('Season'):
        assert (group['Wins'] + group['Draws'] + group['Losses']).round(1).eq(34).all()
        assert group['TitleProb'].sum() == pytest.approx(1.0)
        assert group['RelegationProb'].sum() == pytest.approx(2.0)
        assert group['PlayoffProb'].sum() == pytest.approx(1.0)
    plain = simulate.summarize_simulations(results, teams, direct=3, playoff=False)
    assert 'PlayoffProb' not in plain.columns
    assert plain.groupby('Season')['RelegationProb'].sum().iloc[0] == pytest.approx(3.0)


def test_playoff_leagues_have_their_own_targets_and_stakes():
    assert [label for label, _, _ in insights.scenario_targets(3, False)] == ['stay up', 'finish top four', 'win the title']
    targets = insights.scenario_targets(2, True)
    assert [label for label, _, _ in targets] == ['avoid direct relegation', 'stay up without a play-off',
                                                  'finish top four', 'win the title']
    positions = np.arange(1, 19)
    assert positions[targets[0][1](positions, 18)].max() == 16
    assert positions[targets[1][1](positions, 18)].max() == 15
    others = np.tile(np.arange(17, 0, -1), (2, 1))
    assert list(targets[0][2](others, 18)) == [2, 2]
    assert list(targets[1][2](others, 18)) == [3, 3]
    twenty = np.tile(np.arange(19, 0, -1), (1, 1))
    assert insights.scenario_targets(3, False)[0][2](twenty, 20)[0] == 3
    metrics = {key: test for key, _, test in insights.stake_metrics(2, True)}
    assert list(positions[metrics['RelegationProb'](positions, 18)]) == [17, 18]
    assert list(positions[metrics['PlayoffProb'](positions, 18)]) == [16]


def test_germany_ranks_goal_difference_and_goals_before_meetings():
    rows = [('A', 'B', 1, 0), ('B', 'A', 0, 0), ('B', 'C', 5, 0), ('C', 'A', 1, 0)]
    assert _ranked(rows, ['A', 'B', 'C'], head_to_head='germany')[0] == 'B'


def test_germany_uses_the_meetings_when_goals_are_level():
    rows = [('A', 'B', 2, 1), ('B', 'A', 1, 1), ('A', 'C', 0, 1), ('B', 'C', 1, 0), ('C', 'B', 0, 0), ('C', 'A', 0, 0)]
    table = main.actual_table(_mini_results(rows), ['A', 'B', 'C'], head_to_head='germany')
    level = table[table['Team'].isin(['A', 'B'])]
    assert level['Points'].nunique() == 1 and level['GoalDiff'].nunique() == 1
    assert list(level['Team']) == ['A', 'B']


def test_bundesliga_names_reach_one_spelling():
    league = leagues.LEAGUES['bundesliga']
    assert league['names']["M'gladbach"] == league['aliases']['Borussia Mönchengladbach']
    assert league['names']['FC Koln'] == league['aliases']['1. FC Köln']
    assert len(set(league['aliases'].values())) == len(league['aliases']) == 17
    assert dashboard.club_slug(league['aliases']['1. FC Köln']) == 'koln'


def test_france_uses_the_meetings_before_goals_scored():
    rows = [('A', 'B', 1, 0), ('B', 'A', 1, 1), ('A', 'C', 0, 1), ('B', 'C', 5, 4)]
    table = main.actual_table(_mini_results(rows), ['A', 'B', 'C'], head_to_head='france')
    assert table['Points'].tolist() == [4, 4, 3]
    assert table['GoalDiff'].tolist() == [0, 0, 0]
    assert table['Team'].tolist() == ['A', 'B', 'C']
    goals_first = main.actual_table(_mini_results(rows), ['A', 'B', 'C'], head_to_head=False)
    assert goals_first.set_index('Team')['GoalDiff'].eq(0).all()


def test_france_ranks_goal_difference_before_the_meetings():
    rows = [('A', 'B', 1, 0), ('B', 'A', 0, 0), ('B', 'C', 9, 0), ('C', 'A', 1, 0)]
    assert _ranked(rows, ['A', 'B', 'C'], head_to_head='france')[0] == 'B'


def test_eighteen_club_french_season_ranks_every_simulation(engineered):
    results, teams, season = _eighteen_club_results(engineered, 'france')
    for table in results['tables'].values():
        assert table['Ladder'] == 'france' and 'TitleSwap' not in table
        positions = simulate.finishing_positions(table)
        assert all(sorted(row) == list(range(1, 19)) for row in positions)
        ordered = np.take_along_axis(table['Points'], np.argsort(positions, axis=1), axis=1)
        assert (np.diff(ordered, axis=1) <= 0).all()


def _double_listed_fixtures():
    teams = [f'Club{i}' for i in range(18)]
    rows = [(home, away) for home in teams for away in teams if home != away]
    frame = pd.DataFrame(rows, columns=['home_team_name', 'away_team_name'])
    frame['kickoff_utc'] = '2026-09-01 19:00'
    broken = frame.index[(frame['home_team_name'] == 'Club1') & (frame['away_team_name'] == 'Club0')][0]
    frame.loc[broken, ['home_team_name', 'away_team_name', 'kickoff_utc']] = ['Club0', 'Club1', '2027-03-05 23:00']
    return frame


def test_a_return_leg_listed_the_wrong_way_round_is_corrected_with_a_warning(capsys):
    frame = _double_listed_fixtures()
    assert 'duplicate fixtures' in schedule.schedule_problems(frame, 18)
    repaired = schedule.repair_reversed_legs(frame)
    assert schedule.schedule_problems(repaired, 18) == []
    moved = repaired[(repaired['home_team_name'] == 'Club1') & (repaired['away_team_name'] == 'Club0')]
    assert moved['kickoff_utc'].tolist() == ['2027-03-05 23:00']
    assert '::warning::' in capsys.readouterr().out


def test_other_duplicate_fixtures_are_still_rejected(capsys):
    frame = _double_listed_fixtures()
    tripled = pd.concat([frame, frame[(frame['home_team_name'] == 'Club0') & (frame['away_team_name'] == 'Club1')].head(1)])
    assert schedule.schedule_problems(schedule.repair_reversed_legs(tripled), 18) != []
    clean = schedule.repair_reversed_legs(_double_listed_fixtures())
    capsys.readouterr()
    pd.testing.assert_frame_equal(schedule.repair_reversed_legs(clean), clean)
    assert capsys.readouterr().out == ''


def test_ligue_1_names_reach_one_spelling():
    league = leagues.LEAGUES['ligue-1']
    assert league['names']['Paris SG'] == league['aliases']['Paris Saint-Germain']
    assert len(set(league['aliases'].values())) == 17 and len(league['aliases']) == 19
    assert league['aliases']['ESTAC Troyes'] == league['aliases']['Estac Troyes'] == 'Troyes'
    assert dashboard.club_slug(league['names']['St Etienne']) == 'saint-etienne'


def test_a_local_midnight_placeholder_is_not_shown_as_a_time(monkeypatch):
    from zoneinfo import ZoneInfo
    monkeypatch.setattr(site_builder, 'LOCAL_ZONE', ZoneInfo('Europe/Paris'))
    assert site_builder.local_time(pd.Timestamp('2027-03-05 23:00', tz='UTC')) == 'Sat 6 Mar, time TBC'
    assert site_builder.local_time(pd.Timestamp('2027-05-01 22:00', tz='UTC')) == 'Sun 2 May, time TBC'
    assert site_builder.local_time(pd.Timestamp('2027-03-05 19:45', tz='UTC')) == 'Fri 5 Mar, 20:45'


def test_premier_league_keeps_its_own_model():
    assert leagues.LEAGUE['pooled'] is False
    assert features.FEATURE_COLUMNS[-2:] == features.STRENGTH_COLUMNS
    assert [key for key, league in leagues.LEAGUES.items() if league['pooled']] == ['serie-a', 'laliga', 'bundesliga', 'ligue-1']


def _strength_rows(goals):
    return pd.DataFrame([{'home_team_name': h, 'away_team_name': a, 'home_team_score': hg, 'away_team_score': ag, 'home_xg': hg, 'away_xg': ag,
                          'home_shots': 9, 'away_shots': 9, 'home_shots_on_target': 4, 'away_shots_on_target': 4,
                          'home_corners': 5, 'away_corners': 5} for h, a, hg, ag in goals])


def test_xg_is_used_then_shots_then_goals():
    rows = _strength_rows([('A', 'B', 3, 0)] * 3)
    rows['home_xg'] = [1.4, np.nan, np.nan]
    rows.loc[2, ['home_shots', 'away_shots', 'home_shots_on_target', 'away_shots_on_target']] = 0
    weights = features.SHOT_XG
    from_shots = weights['on_target'] * 4 + weights['off_target'] * 5 + weights['corner'] * 5 + weights['home'] + weights['base']
    assert features.chance_quality(rows, 'home').tolist() == pytest.approx([1.4, from_shots, 3.0])
    assert features.performance(3.0, 1.4) == pytest.approx(features.XG_SHARE * 1.4 + (1 - features.XG_SHARE) * 3.0)


def test_xg_history_fills_gaps_without_replacing_recorded_values(tmp_path):
    path = tmp_path / 'xg.csv'
    pd.DataFrame([{'season': 2024, 'home_team_name': 'A', 'away_team_name': 'B', 'home_xg': 1.1, 'away_xg': 0.4}]).to_csv(path, index=False)
    rows = pd.DataFrame({'season': [2024, 2024, 2024, 2025], 'tier': [1, 1, 2, 1], 'home_team_name': ['A', 'A', 'A', 'A'],
                         'away_team_name': ['B', 'B', 'B', 'B'], 'home_xg': [np.nan, 2.0, np.nan, np.nan], 'away_xg': [np.nan, 0.9, np.nan, np.nan]})
    filled = features.add_xg_history(rows, path)
    assert filled['home_xg'].fillna(-1).tolist() == [1.1, 2.0, -1, -1]
    assert rows['home_xg'].isna().sum() == 3


def test_xg_history_matches_the_results_on_file():
    history = pd.read_csv(features.XG_HISTORY_PATH)
    assert not history.duplicated(features.XG_KEY).any()
    assert history[['home_xg', 'away_xg']].notna().all().all() and history[['home_xg', 'away_xg']].max().max() < 9
    top = [pd.read_csv(os.path.join(ROOT, leagues.league_path('data', league, 'matches.csv')), low_memory=False) for league in leagues.LEAGUES.values()]
    top = pd.concat([frame[frame['tier'] == 1] for frame in top])
    assert len(history.merge(top[features.XG_KEY], on=features.XG_KEY)) == len(history)


def test_missing_xg_is_reported():
    rows = pd.DataFrame({'division': pipeline_checks.TOP_DIVISION, 'season': 2026, 'match_date': '2026-12-20', 'home_xg': [1.0] * 12 + [np.nan] * 8})
    assert '8 of the last 20' in pipeline_checks.missing_xg_warning(rows, 2026)
    assert pipeline_checks.missing_xg_warning(rows.assign(home_xg=1.0), 2026) is None
    assert pipeline_checks.missing_xg_warning(rows, 2027) is None


def test_goal_strengths_only_use_earlier_matches():
    base = [('A', 'B', 3, 0), ('B', 'A', 1, 1), ('A', 'C', 2, 2)]
    changed = base[:2] + [('A', 'C', 9, 0)]
    first, attack, defence = features.goal_strengths(_strength_rows(base))
    second, _, _ = features.goal_strengths(_strength_rows(changed))
    np.testing.assert_array_equal(first, second)
    assert first[0] == pytest.approx(np.log([features.STRENGTH_HOME_GOALS, features.STRENGTH_AWAY_GOALS]))
    step = features.STRENGTH_RATE * (3 - 1.5) / 1.5
    concede = features.STRENGTH_RATE * (0 - 1.2) / 1.5
    assert first[1][1] == pytest.approx(np.log(1.2) + step - (-step))
    assert first[1][0] == pytest.approx(np.log(1.5) + concede - (-concede))


def test_simulator_updates_goal_strengths_like_training(engineered):
    history = engineered[engineered['season'] < int(engineered['season'].max())]
    teams = ['Arsenal', 'Chelsea']
    _, ratings = features.compute_elo(history)
    state = simulate.init_state(history, ratings, teams, 1)
    hg, ag = np.array([3]), np.array([1])
    simulate._update_ratings(state, np.array([0]), np.array([0]), np.array([1]), hg, ag, np.array([6]), np.array([3]),
                             np.array([2.2]), np.array([0.7]))
    extra = _strength_rows([('Arsenal', 'Chelsea', 3, 1)]).assign(home_xg=2.2, away_xg=0.7)
    columns = list(extra.columns)
    ordered = history.sort_values(['match_date', 'tier', 'match_id'], kind='mergesort')
    _, attack, defence = features.goal_strengths(pd.concat([ordered[columns], extra], ignore_index=True))
    assert state['goal_attack'][0].tolist() == pytest.approx([attack['Arsenal'], attack['Chelsea']])
    assert state['goal_defence'][0].tolist() == pytest.approx([defence['Arsenal'], defence['Chelsea']])


def test_pooled_league_simulation_features_match_training_features():
    import subprocess
    script = """
import numpy as np, features, simulate, main
assert features.FEATURE_COLUMNS[-2:] == features.STRENGTH_COLUMNS
frame, _ = features.engineer_features(features.load_data(main.DATA_PATH))
top = frame[(frame['division'] == features.TOP_DIVISION) & (frame['season'] < frame['season'].max())]
season = int(top['season'].max())
day = top[top['season'] == season]['match_date'].sort_values().iloc[150]
fixtures = top[top['match_date'] == day]
history = frame[frame['match_date'] < day]
_, ratings = features.compute_elo(history)
teams = sorted(set(fixtures['home_team_name']) | set(fixtures['away_team_name']))
index = {t: i for i, t in enumerate(teams)}
state = simulate.init_state(history, ratings, teams, 1)
previous = features.team_prev_tier_map(history, season)
prev = np.array([previous.get(t, 1.0) for t in teams])
home = np.array([index[t] for t in fixtures['home_team_name']])
away = np.array([index[t] for t in fixtures['away_team_name']])
simulated = simulate.fixture_features(state, np.zeros(len(home), dtype=int), home, away, prev)
np.testing.assert_allclose(simulated.values, fixtures[features.FEATURE_COLUMNS].values, rtol=1e-9, atol=1e-9)
cutoff = day
pool = main.training_before(frame, cutoff)
assert pool['match_date'].max() < cutoff
assert set(pool['division']) >= {'Premier League', features.TOP_DIVISION}
assert len(pool) > 3 * len(main.training_rows(frame[frame['match_date'] < cutoff]))
print('ok', len(fixtures))
"""
    for key in ['serie-a', 'ligue-1']:
        out = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True,
                             env=dict(os.environ, EPLCAST_LEAGUE=key))
        assert out.returncode == 0, out.stderr[-2000:]
        assert out.stdout.startswith('ok')



def test_market_parse_removes_margin_and_skips_bad_rows():
    import market
    text = ('\ufeffDiv,Date,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\n'
            'E0,01/01/2027,Chelsea,Liverpool,2.0,4.0,4.0\n'
            'E0,01/01/2027,Arsenal,Everton,,3.0,4.0\n'
            'D1,01/01/2027,Bayern Munich,Paderborn,1.1,9,13\n')
    result = market.parse_market(text, 'E0')
    assert list(result) == [('Chelsea', 'Liverpool')]
    away, draw, home = result[('Chelsea', 'Liverpool')]
    assert abs(away + draw + home - 1) < 1e-9
    assert abs(home - 0.5) < 1e-9 and abs(draw - 0.25) < 1e-9
    assert market.parse_market('nonsense\n1\n', 'E0') == {}


def test_prediction_log_keeps_old_market_values(tmp_path):
    path = str(tmp_path / 'log.csv')
    row = {'predicted_on': '2026-10-01', 'season': 2026, 'kickoff_utc': '2099-01-01 15:00', 'home_team_name': 'A',
           'away_team_name': 'B', 'p_home': 0.5, 'p_draw': 0.3, 'p_away': 0.2,
           'm_home': 0.6, 'm_draw': 0.25, 'm_away': 0.15}
    insights.update_prediction_log([row], '2026-10-01', path)
    blank = dict(row, m_home=float('nan'), m_draw=float('nan'), m_away=float('nan'))
    combined = insights.update_prediction_log([blank], '2026-10-02', path)
    assert combined.loc[0, 'm_home'] == 0.6 and combined.loc[0, 'predicted_on'] == '2026-10-01'


def test_matches_page_labels_both_sources():
    import site_builder
    base = {'kickoff': pd.Timestamp('2099-01-01 15:00', tz='UTC'), 'home': 'Arsenal', 'away': 'Chelsea', 'round': 1,
            'p': (0.2, 0.3, 0.5), 'stakes': {}}
    both = site_builder.build_matches_page({'upcoming': [dict(base, market=(0.25, 0.25, 0.5))]})
    assert 'Bookmakers' in both and 'margin removed' in both
    without = site_builder.build_matches_page({'upcoming': [dict(base, market=None)]})
    assert 'margin removed' not in without and 'odds are added here once' in without
    assert 'Expected goals 1.6' not in without
    with_goals = site_builder.build_matches_page({'upcoming': [dict(base, market=None, goals=(1.62, 1.08))]})
    assert 'Expected goals 1.6 \u2013 1.1. Likeliest score 1\u20131' in with_goals


def test_known_wrong_source_date_is_corrected_only_for_that_match():
    fixes = leagues.LEAGUES['laliga']['date_fixes']
    assert fixes == {('Rayo Vallecano', 'Athletic Club', '2026-10-10'): '2026-12-09'}
    rows = uefa_data.parse_main(b'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nSP1,10/10/2026,Vallecano,Ath Bilbao,0,5\n'
                                b'SP1,10/10/2026,Getafe,Sevilla,1,0\n', 'SP1')
    assert rows['date'].tolist() == ['2026-12-09', '2026-10-10']


def _toy_matches(count=600, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, 3))
    home = rng.poisson(np.exp(0.3 + 0.3 * x[:, 0]))
    away = rng.poisson(np.exp(0.1 - 0.3 * x[:, 0]))
    results = np.where(home > away, 'home team win', np.where(home < away, 'away team win', 'draw'))
    return pd.DataFrame(x, columns=['a', 'b', 'c']), pd.Series(results), home, away


def test_blended_model_gives_valid_probabilities_in_class_order():
    x, results, home, away = _toy_matches()
    model = models.BlendedMatchModel(C=0.8).fit(x, results, home, away)
    p = model.predict_proba(x)
    assert list(model.classes_) == ['away team win', 'draw', 'home team win']
    assert np.allclose(p.sum(axis=1), 1.0) and (p > 0).all()
    strong, weak = p[x['a'].values > 1].mean(axis=0), p[x['a'].values < -1].mean(axis=0)
    assert strong[2] > weak[2] and strong[0] < weak[0]


def test_blended_model_needs_all_three_results():
    x, results, home, away = _toy_matches()
    keep = (results != 'draw').values
    with pytest.raises(ValueError):
        models.BlendedMatchModel().fit(x[keep], results[keep], home[keep], away[keep])


def test_goal_outcomes_match_a_direct_sum():
    home_rate, away_rate = 1.6, 1.1
    joint = np.outer(models.goal_chances(np.array([home_rate]))[0], models.goal_chances(np.array([away_rate]))[0])
    expected = np.array([np.triu(joint, 1).sum(), np.trace(joint), np.tril(joint, -1).sum()])
    assert np.allclose(models.goal_outcomes(np.array([home_rate]), np.array([away_rate]))[0], expected / expected.sum())


def test_likely_score_is_the_most_probable_score():
    home, away, chance = models.likely_score(2.4, 0.6)
    assert (home, away) == (2, 0)
    assert chance == pytest.approx(np.exp(-2.4) * 2.4 ** 2 / 2 * np.exp(-0.6), rel=1e-9)
