import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import uefa_data
import uefa_main
import uefa_model as um

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _match(home, away, hg, ag, rnd=1, kickoff='2026-09-01 19:00', location=''):
    return {'competition': 'champions-league', 'season': 2026, 'round': rnd, 'kickoff_utc': kickoff,
            'home': home, 'away': away, 'hg': hg, 'ag': ag, 'location': location}


def _league_phase(seed=0, played_rounds=8):
    rng = np.random.default_rng(seed)
    teams = [f'Club {i:02d}' for i in range(36)]
    rows = []
    for rnd in range(1, 9):
        order = rng.permutation(36)
        for k in range(18):
            home, away = teams[order[2 * k]], teams[order[2 * k + 1]]
            score = (int(rng.integers(0, 4)), int(rng.integers(0, 4))) if rnd <= played_rounds else (np.nan, np.nan)
            rows.append(_match(home, away, *score, rnd=rnd, kickoff=f'2026-{9 + rnd // 4:02d}-{1 + rnd:02d} 19:00'))
    return pd.DataFrame(rows), teams


def test_table_breaks_ties_in_uefa_order():
    rows = [_match('A', 'X', 1, 0), _match('Y', 'B', 0, 1), _match('X', 'B', 2, 2), _match('A', 'Y', 2, 2),
            _match('C', 'Z', 0, 0), _match('Z', 'C', 0, 0)]
    table = um.league_phase_table(pd.DataFrame(rows), ['A', 'B', 'C', 'X', 'Y', 'Z'])
    order = list(table['team'])
    assert order.index('B') < order.index('A')
    a = table.set_index('team').loc['A']
    assert (a['points'], a['goal_diff'], a['goals_for']) == (4, 1, 3)


def test_table_uses_away_goals_then_wins():
    rows = [_match('A', 'X', 2, 1), _match('Y', 'B', 1, 2), _match('X', 'A', 0, 0), _match('B', 'Y', 0, 0)]
    order = list(um.league_phase_table(pd.DataFrame(rows), ['A', 'B', 'X', 'Y'])['team'])
    assert order[:2] == ['B', 'A']


def test_simulation_probabilities_add_up():
    frame, teams = _league_phase(played_rounds=5)
    ratings = {t: float(i * 5) for i, t in enumerate(teams)}
    result = um.simulate_competition(frame, ratings, (0.3, 0.1, 0.7), 300)
    totals = result[um.OUTCOMES].sum()
    expected = {'top8': 8, 'playoff': 16, 'eliminated': 12, 'round16': 16, 'quarter': 8, 'semi': 4, 'final': 2, 'winner': 1}
    for key, value in expected.items():
        assert totals[key] == pytest.approx(value, abs=1e-9)
    assert np.allclose(np.vstack(result['position_probabilities']).sum(0), 1)


def test_bracket_with_certain_results_follows_uefa_seeding():
    frame, teams = _league_phase()
    table = um.league_phase_table(frame, teams)
    position = {team: i + 1 for i, team in enumerate(table['team'])}
    ratings = {team: 10000.0 - 200 * position[team] for team in teams}
    result = um.simulate_competition(frame, ratings, (0.3, 0.0, 4.0), 50).set_index('team')
    by_position = result.loc[list(table['team'])]
    assert by_position['winner'].iloc[0] == 1
    assert list(by_position['final'].iloc[:2]) == [1, 1]
    assert by_position['semi'].iloc[:4].tolist() == [1, 1, 1, 1]
    assert by_position['quarter'].iloc[:8].sum() == 8
    assert by_position['round16'].iloc[16:].sum() == 0


def test_published_knockout_result_is_respected():
    frame, teams = _league_phase()
    table = list(um.league_phase_table(frame, teams)['team'])
    ninth, twenty_fourth = table[8], table[23]
    legs = pd.DataFrame([_match(ninth, twenty_fourth, 0, 3, rnd=9, kickoff='2027-02-17 20:00'),
                         _match(twenty_fourth, ninth, 0, 1, rnd=10, kickoff='2027-02-24 20:00')])
    ratings = {team: 10000.0 - 200 * (table.index(team) + 1) for team in teams}
    result = um.simulate_competition(pd.concat([frame, legs], ignore_index=True), ratings, (0.3, 0.0, 4.0), 30).set_index('team')
    assert result.loc[twenty_fourth, 'round16'] == 1
    assert result.loc[ninth, 'round16'] == 0


def test_neutral_flags_mark_finals_and_moved_venues():
    rows = [_match('A', 'B', 1, 0, rnd=1, location='Home A'), _match('A', 'C', 1, 0, rnd=2, location='Home A'),
            _match('A', 'D', 1, 0, rnd=3, location='Elsewhere')]
    flags = um.neutral_flags(pd.DataFrame(rows))
    assert flags.tolist() == [False, False, True]


def test_outcome_probabilities_are_valid():
    probs = um.outcome_probabilities((0.3, 0.12, 0.7), [-300, 0, 300], [False, True, False])
    assert np.allclose(probs.sum(1), 1)
    assert probs[2, 2] > probs[1, 2] > probs[0, 2]
    assert probs[1, 0] == pytest.approx(probs[1, 2])


def test_domestic_dates_parse_both_formats():
    raw = b'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nE0,12/08/2017,Arsenal,Leicester,4,3\nE0,13/08/17,Brighton,Man City,0,2\n'
    rows = uefa_data.parse_main(raw, 'E0')
    assert rows['date'].tolist() == ['2017-08-12', '2017-08-13']


def test_prediction_log_keeps_date_when_unchanged(tmp_path):
    path = str(tmp_path / 'log.csv')
    row = {'predicted_on': '2026-12-01', 'season': 2026, 'round': 7, 'kickoff_utc': '2027-01-19 20:00',
           'home_team_name': 'A', 'away_team_name': 'B', 'p_home': 0.5, 'p_draw': 0.25, 'p_away': 0.25}
    uefa_main.update_log([row], path, '2026-12-01')
    log = uefa_main.update_log([dict(row, predicted_on='2026-12-04')], path, '2026-12-04')
    assert log['predicted_on'].tolist() == ['2026-12-01']
    log = uefa_main.update_log([dict(row, predicted_on='2026-12-08', p_home=0.6, p_away=0.15)], path, '2026-12-08')
    assert log['predicted_on'].tolist() == ['2026-12-08'] and len(log) == 1


@pytest.mark.saved_data
def test_name_map_targets_exist_in_domestic_data():
    domestic = pd.read_csv(os.path.join(ROOT, uefa_data.DOMESTIC_PATH))
    clubs = set(domestic['home']) | set(domestic['away'])
    unrated = {'Omonia', 'Crvena Zvezda', 'Dinamo Zagreb', 'Shakhtar Donetsk', 'Maccabi Haifa', 'Viktoria Plzen',
               'CSKA Sofia', 'Slovan Bratislava', 'Hapoel Beer-Sheva', 'Lincoln Red Imps', 'Maccabi Tel-Aviv'}
    missing = sorted(v for v in set(um.UEFA_NAMES.values()) if v not in clubs and v not in unrated)
    assert missing == []


@pytest.mark.saved_data
def test_generated_uefa_pages():
    for folder in ('champions-league', 'europa-league'):
        page = open(os.path.join(ROOT, 'docs', folder, 'index.html')).read()
        assert page.count('<tr class=') == 36
        assert 'Top 8' in page and 'Win' in page
        assert '<script' not in page


def test_level_tie_uses_published_winner():
    frame, teams = _league_phase()
    table = list(um.league_phase_table(frame, teams)['team'])
    ninth, twenty_fourth = table[8], table[23]
    legs = pd.DataFrame([_match(twenty_fourth, ninth, 1, 1, rnd=9, kickoff='2027-02-17 20:00'),
                         dict(_match(ninth, twenty_fourth, 0, 0, rnd=10, kickoff='2027-02-24 20:00'), winner=twenty_fourth)])
    ratings = {team: 10000.0 - 200 * (table.index(team) + 1) for team in teams}
    result = um.simulate_competition(pd.concat([frame, legs], ignore_index=True), ratings, (0.3, 0.0, 4.0), 20).set_index('team')
    assert result.loc[twenty_fourth, 'round16'] == 1


def test_feed_parsing_keeps_winner():
    raw = (b'[{"RoundNumber": 17, "DateUtc": "2026-05-30 16:00:00Z", "HomeTeam": "Paris", "AwayTeam": "Arsenal", '
           b'"HomeTeamScore": 1, "AwayTeamScore": 1, "Winner": "Paris", "Location": "X"}]')
    frame = uefa_data.parse_feed(raw, 'champions-league', 2025)
    assert frame.loc[0, 'winner'] == 'Paris' and frame.loc[0, 'kickoff_utc'] == '2026-05-30 16:00'


def test_live_record_scores_only_played_logged_matches():
    frame = pd.DataFrame([_match('A', 'B', 2, 0, rnd=1), _match('C', 'D', np.nan, np.nan, rnd=1)])
    log = pd.DataFrame([{'season': 2026, 'round': 1, 'home_team_name': h, 'away_team_name': a,
                         'p_home': 0.6, 'p_draw': 0.2, 'p_away': 0.2} for h, a in (('A', 'B'), ('C', 'D'))])
    live = uefa_main.live_record(log, frame, 2026)
    assert live['matches'] == 1 and live['accuracy'] == 1.0
    assert live['log_loss'] == pytest.approx(-np.log(0.6))
    assert 'Sample too small' in uefa_main.live_section(live)
    assert uefa_main.live_record(log, frame, 2025) is None
