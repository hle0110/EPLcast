import json
import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import club_names
import leagues
import pipeline_checks
import schedule
import uefa_data
import uefa_main
import uefa_model as um
import update_all


def _season_rows(season, tier, clubs):
    pairs = list(zip(clubs[0::2], clubs[1::2]))
    division = {1: 'Premier League', 2: 'Championship'}.get(tier, 'League One')
    return pd.DataFrame({'season': season, 'tier': tier, 'division': division, 'match_date': f'{season}-08-20',
                         'home_team_name': [h for h, _ in pairs], 'away_team_name': [a for _, a in pairs]})


def _fixture_list(clubs, season):
    rows = [(season, 1, f'{season}-08-20 14:00', h, a) for h in clubs for a in clubs if h != a]
    return pd.DataFrame(rows, columns=schedule.SCHEDULE_COLUMNS)


TOP = [f'Top {name}' for name in 'Alba Birch Cedar Dune Ember Fjord Grove Haven Iris Jade Kestrel Larch Maple North Onyx Pearl Quartz River Slate Thorn'.split()]
SECOND = ['Nürnberg', 'Hellas Verona', 'Real Valladolid', 'Metz'] + [f'Second {name}' for name in 'Umber Vale Willow Yarrow'.split()]


@pytest.mark.parametrize('listed, club', [
    ('1. FC Nürnberg', 'Nürnberg'), ('VfL Wolfsburg', 'Wolfsburg'), ('Hertha BSC', 'Hertha'), ('Real Valladolid CF', 'Real Valladolid'),
    ('AS Saint-Étienne', 'Saint-Étienne'), ('UD Las Palmas', 'Las Palmas'), ('Hellas Verona', 'Verona'), ('Sheffield Weds', 'Sheffield Wednesday')])
def test_new_spellings_are_matched(listed, club):
    others = ['Hannover', 'Darmstadt', 'Real Oviedo', 'Amiens', 'Levante', 'Venezia', 'Sheffield United', 'Hamburg']
    assert club_names.match_names([listed], others + [club]) == {listed: club}


def test_unclear_spellings_are_left_alone():
    assert club_names.match_names(['Spurs'], ['Tottenham Hotspur', 'Southampton']) == {}
    assert club_names.match_names(['AEK Larnaca', 'Inter Escaldes'], ['AEK', 'Inter'], min_score=uefa_main.SAFE_SPELLING_SCORE) == {}


def test_promoted_clubs_are_renamed_from_last_seasons_results(tmp_path):
    path = tmp_path / 'matches.csv'
    pd.concat([_season_rows(2026, 1, TOP), _season_rows(2026, 2, SECOND)]).to_csv(path, index=False)
    listed = TOP[:17] + ['1. FC Nürnberg', 'Verona', 'FC Metz']
    frame = schedule.match_new_spellings(_fixture_list(listed, 2027), 2027, str(path))
    assert set(frame['home_team_name']) == set(TOP[:17] + ['Nürnberg', 'Hellas Verona', 'Metz'])
    saved = tmp_path / 'fixtures.csv'
    frame.to_csv(saved, index=False)
    assert schedule.announced_clubs(pd.read_csv(path), 2027, str(saved)) == sorted(set(frame['home_team_name']))


def test_season_is_not_announced_with_an_unknown_club(tmp_path):
    saved = tmp_path / 'fixtures.csv'
    _fixture_list(TOP[:19] + ['Mystery'], 2027).to_csv(saved, index=False)
    history = pd.concat([_season_rows(2026, 1, TOP), _season_rows(2026, 2, SECOND)])
    assert schedule.announced_clubs(history, 2027, str(saved)) is None
    assert schedule.announced_clubs(history, 2028, str(saved)) is None


def _write_health_files(tmp_path, results, fixtures):
    data, listed = tmp_path / 'matches.csv', tmp_path / 'fixtures.csv'
    results.to_csv(data, index=False)
    fixtures.to_csv(listed, index=False)
    return str(data), str(listed)


def test_summer_without_a_new_fixture_list_is_not_a_failure(tmp_path):
    files = _write_health_files(tmp_path, _season_rows(2026, 1, TOP), _fixture_list(TOP, 2026).iloc[:10])
    assert pipeline_checks.check_files(*files, pd.Timestamp('2027-07-06 13:00')) == ([], [])


def test_started_season_without_a_fixture_list_is_degraded_not_blocked(tmp_path):
    results = pd.concat([_season_rows(2026, 1, TOP), _season_rows(2027, 1, TOP)])
    files = _write_health_files(tmp_path, results, _fixture_list(TOP, 2026).iloc[:10])
    blocking, degraded = pipeline_checks.check_files(*files, pd.Timestamp('2027-08-24 13:00'))
    assert blocking == [] and any('stale' in problem for problem in degraded)


def test_too_many_clubs_still_blocks_the_update(tmp_path):
    results = pd.concat([_season_rows(2026, 1, TOP), _season_rows(2027, 1, TOP + ['Extra One', 'Extra Two'])])
    files = _write_health_files(tmp_path, results, _fixture_list(TOP, 2027))
    blocking, _ = pipeline_checks.check_files(*files, pd.Timestamp('2027-08-24 13:00'))
    assert any('22 clubs' in problem for problem in blocking)


def test_uefa_update_survives_summer_without_a_fixture_list(tmp_path, monkeypatch):
    domestic = pd.DataFrame([['2027-05-01', 'E0', 'A', 'B', 1, 0]], columns=uefa_data.DOMESTIC_COLUMNS)
    saved = pd.DataFrame([['champions-league', 2026, 17, '2027-05-29 16:00', 'A', 'B', 1, 0, 'X', 'A']], columns=uefa_data.MATCH_COLUMNS)
    monkeypatch.setattr(uefa_data, 'DOMESTIC_PATH', str(tmp_path / 'domestic.csv'))
    monkeypatch.setattr(uefa_data, 'MATCHES_PATH', str(tmp_path / 'matches.csv'))
    domestic.to_csv(uefa_data.DOMESTIC_PATH, index=False)
    saved.to_csv(uefa_data.MATCHES_PATH, index=False)
    monkeypatch.setattr(uefa_data, 'domestic_frames', lambda seasons: [domestic])
    monkeypatch.setattr(uefa_data, 'uefa_frames', lambda seasons: [])
    uefa_data.update(today='2027-07-06')
    assert len(pd.read_csv(uefa_data.MATCHES_PATH)) == 1


def test_new_uefa_spellings_are_learned_only_when_safe(monkeypatch):
    monkeypatch.setattr(um, 'UEFA_NAMES', dict(um.UEFA_NAMES))
    domestic = pd.DataFrame({'home': ['Union Berlin', 'AEK'], 'away': ['Kaiserslautern', 'Aris']})
    matches = pd.DataFrame({'season': 2026, 'home': ['1. FC Kaiserslautern'], 'away': ['AEK Larnaca']})
    uefa_main.learn_spellings(domestic, matches, 2026)
    assert um.rating_name('1. FC Kaiserslautern') == 'Kaiserslautern'
    assert um.rating_name('AEK Larnaca') == 'AEK Larnaca'


def _fake_target(tmp_path):
    for folder in ('data', 'docs', 'predictions'):
        (tmp_path / folder / 'x').mkdir(parents=True)
        (tmp_path / folder / 'x' / 'old.txt').write_text('good')
    return {'key': 'x', 'name': 'X', 'paths': [os.path.join(f, 'x') for f in ('data', 'docs', 'predictions')], 'env': {},
            'steps': [('one.py', {0, 1}), ('two.py', {0, 3})], 'outputs': [(os.path.join('docs', 'x', 'projection.json'), 2, 'title')],
            'pages': [('X', 'x/index.html')]}


def _steps(tmp_path, code, teams):
    (tmp_path / 'one.py').write_text("import sys\nopen('data/x/old.txt', 'w').write('changed')\nopen('data/x/new.txt', 'w').write('x')\nsys.exit(1)\n")
    (tmp_path / 'two.py').write_text(f"import json, sys\njson.dump({{'teams': {teams!r}}}, open('docs/x/projection.json', 'w'))\n"
                                     f"print('::error::something broke')\nsys.exit({code})\n")


GOOD_TEAMS = [{'team': 'A', 'title': 0.6}, {'team': 'B', 'title': 0.4}]


def test_failed_competition_goes_back_to_its_last_good_files(tmp_path):
    target = _fake_target(tmp_path)
    _steps(tmp_path, 1, GOOD_TEAMS)
    result = update_all.run_target(target, str(tmp_path))
    assert result['state'] == update_all.FAILED and 'something broke' in result['reasons'][0]
    assert (tmp_path / 'data' / 'x' / 'old.txt').read_text() == 'good'
    assert not (tmp_path / 'data' / 'x' / 'new.txt').exists()
    assert not (tmp_path / 'docs' / 'x' / 'projection.json').exists()


def test_nonsense_output_is_not_published(tmp_path):
    target = _fake_target(tmp_path)
    _steps(tmp_path, 0, [{'team': 'A', 'title': 0.6}, {'team': 'B', 'title': 0.9}])
    assert update_all.run_target(target, str(tmp_path))['state'] == update_all.FAILED
    assert (tmp_path / 'data' / 'x' / 'old.txt').read_text() == 'good'


def test_good_and_degraded_updates_are_kept(tmp_path):
    target = _fake_target(tmp_path)
    _steps(tmp_path, 3, GOOD_TEAMS)
    assert update_all.run_target(target, str(tmp_path))['state'] == update_all.DEGRADED
    _steps(tmp_path, 0, GOOD_TEAMS)
    assert update_all.run_target(target, str(tmp_path))['state'] == update_all.OK
    assert (tmp_path / 'data' / 'x' / 'old.txt').read_text() == 'changed'


def test_failed_competition_keeps_its_last_updated_date():
    results = [{'key': 'a', 'name': 'A', 'state': update_all.FAILED, 'reasons': ['down']}, {'key': 'b', 'name': 'B', 'state': update_all.OK, 'reasons': []}]
    entries = update_all.status_entries(results, {'a': {'last_updated': '2027-01-01'}}, '2027-01-08')
    assert [entry['last_updated'] for entry in entries] == ['2027-01-01', '2027-01-08']
    assert 'down' in update_all.problem_report(entries) and '**B**' not in update_all.problem_report(entries)
    page = update_all.status_page(entries, {'a': [('A', 'a/index.html')], 'b': [('B', 'b/index.html')]}, 'today')
    assert '2027-01-01' in page and '<script' not in page


def test_every_competition_is_updated_once():
    targets = update_all.targets()
    assert [t['key'] for t in targets] == list(leagues.LEAGUES) + ['uefa']
    folders = [p for t in targets for p in t['paths']]
    assert len(folders) == len(set(folders))


def test_one_lost_domestic_source_does_not_stop_the_uefa_update(monkeypatch):
    line = b'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nE0,10/10/2026,A,B,0,5\n'
    lost = {'AUT'}

    def fetch(url, missing_ok=False):
        if any(country in url for country in lost):
            raise RuntimeError('gone')
        return line if '/mmz4281/' in url else b'Country,Date,Home,Away,HG,AG\nX,10/10/2026,C,D,1,1\n'

    monkeypatch.setattr(uefa_data, 'fetch', fetch)
    leagues_read = set(pd.concat(uefa_data.domestic_frames([2026]), ignore_index=True)['league'])
    assert 'AUT' not in leagues_read and {'E0', 'POL'} <= leagues_read
    lost.update(uefa_data.EXTRA_COUNTRIES)
    with pytest.raises(RuntimeError):
        uefa_data.domestic_frames([2026])
