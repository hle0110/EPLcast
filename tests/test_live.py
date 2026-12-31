import json
import os
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
import dashboard
import live_model
import live_page
import uefa_main

NODE = shutil.which('node')
needs_node = pytest.mark.skipif(NODE is None, reason='node is not installed')
NOW = pd.Timestamp('2027-01-02 15:00', tz='UTC')


def model():
    with open(live_page.MODEL_PATH) as handle:
        return json.load(handle)


def run_script(body, data=None):
    script = (f"const L=require({json.dumps(live_page.SCRIPT_PATH)});const model=JSON.parse(require('fs').readFileSync({json.dumps(live_page.MODEL_PATH)}));"
              f"const data={json.dumps(data)};const answer=(()=>{{{body}}})();console.log(JSON.stringify(answer===undefined?null:answer));")
    done = subprocess.run([NODE, '-e', script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout)


def event(home='Arsenal', away='Chelsea', score=('1', '0'), state='in', name='STATUS_IN_PROGRESS', period=2, clock="60'", details=(), odds=None):
    return {'date': '2027-01-02T15:00Z', 'status': {'period': period, 'displayClock': clock, 'type': {'name': name, 'state': state, 'description': name}},
            'competitions': [{'details': list(details), 'odds': odds, 'competitors': [
                {'homeAway': 'home', 'score': score[0], 'team': {'id': '1', 'displayName': home}},
                {'homeAway': 'away', 'score': score[1], 'team': {'id': '2', 'displayName': away}}]}]}


def prices(**stages):
    return [None, {'provider': {'name': 'DraftKings'}, 'moneyline': {side: {stage: {'odds': values[i]} for stage, values in stages.items()}
                                                                    for i, side in enumerate(('home', 'draw', 'away'))}}]


MATCH = {'kickoff_utc': '2027-01-02T15:00Z', 'home': 'Arsenal', 'away': 'Chelsea', 'home_win': 0.5, 'draw': 0.26, 'away_win': 0.24,
         'expected_goals': {'home': 1.7, 'away': 1.1}}


def test_saved_model_has_a_pace_for_every_minute():
    m = model()
    assert len(m['pace']) == 92 and min(m['pace']) > 0 and sum(m['pace']) == pytest.approx(1, abs=0.1)
    assert m['own_red'] < 1 < m['other_red'] and len(m['lead']) == 5 and m['lead'][2] == 1
    assert all(first >= second for table in m['added_left'] for first, second in zip(table, table[1:]))


@needs_node
def test_page_calculation_equals_the_tested_model():
    m = model()
    arrays = {**m, 'pace': np.array(m['pace']), 'lead': np.array(m['lead'])}
    rng = np.random.default_rng(4)
    cases = [{'r': rng.uniform(0.4, 3, 2).tolist(), 'p': rng.dirichlet([3, 3, 4]).tolist(), 'l': int(rng.integers(-4, 5)),
              'h': int(rng.integers(0, 3)), 'a': int(rng.integers(0, 3)), 's': int(rng.integers(0, 92))} for _ in range(60)]
    got = run_script('return data.map(c=>L.livePrediction(model,c.r,c.p,c.l,c.h,c.a,{slot:c.s,share:1}));', cases)
    want = [live_model.anchored(arrays, np.array([c['r']]), np.array([c['p']]), np.array([c['l']]), np.array([c['h']]), np.array([c['a']]), c['s'])[0]
            for c in cases]
    np.testing.assert_allclose(got, want, rtol=1e-9)


@needs_node
def test_prediction_moves_with_score_time_and_red_cards():
    red = {'redCard': True, 'team': {'id': '1'}}
    events = [event(score=('0', '0'), period=1, clock="1'"), event(), event(clock="85'"), event(clock="90'+4'"), event(details=[red]),
              event(name='STATUS_HALFTIME', clock="45'")]
    early, lead, late, added, sent_off, half = run_script('return data.events.map(e=>L.predict(model,data.match,L.readEvent(e)));', {'events': events, 'match': MATCH})
    assert early == pytest.approx([0.24, 0.26, 0.5], abs=0.01)
    assert half[2] < lead[2] < late[2] < added[2] < 1
    assert sent_off[2] < lead[2]
    for p in (early, lead, late, added, sent_off, half):
        assert sum(p) == pytest.approx(1) and min(p) > 0


@needs_node
def test_no_live_prediction_when_the_match_state_is_unclear():
    events = [event(state='pre', name='STATUS_SCHEDULED'), event(state='post', name='STATUS_FULL_TIME'), event(period=3, clock="101'"),
              event(clock=''), event(name='STATUS_SUSPENDED'), event(score=(None, 'x'))]
    events[-1]['competitions'][0]['competitors'][0]['score'] = 'abandoned'
    assert run_script('return data.events.map(e=>L.predict(model,data.match,L.readEvent(e)));', {'events': events, 'match': MATCH}) == [None] * 6
    assert run_script('return data.map(L.readEvent);', [{}, {'competitions': []}, {'status': {}, 'competitions': [{}]}]) == [None] * 3


@needs_node
def test_only_current_prices_count_as_live_odds():
    both = prices(close=('-125', '+310', '+295'), current=('+150', '+200', '+210'))
    live, stale, before, missing = run_script('return [L.readOdds(data.both,true),L.readOdds(data.old,true),L.readOdds(data.old,false),L.readOdds([null],true)];',
                                              {'both': both, 'old': prices(close=('-125', 'EVEN', '+295'))})
    assert live['prices'] == pytest.approx([3.1, 3.0, 2.5]) and sum(live['chances']) == pytest.approx(1)
    assert stale is None and missing is None
    assert before['prices'] == pytest.approx([3.95, 2.0, 1.8])
    assert run_script("return ['OFF','',null,'+50','abc'].map(L.decimalOdds);") == [None] * 5


@needs_node
def test_feed_names_find_our_matches():
    def at(home, away, when='2027-01-02T15:00Z'):
        return {'home': home, 'away': away, 'kickoff_utc': when}
    ours = [at('Paris FC', 'Lens'), at('Paris Saint-Germain', 'Lille'), at('Man City', 'Inter'), at('Man Utd', 'Atleti'), at('Rennes', 'Lyon', '2027-01-12T15:00Z')]
    asked = [('Paris Saint-Germain', 'Lille'), ('Paris FC', 'Lens'), ('Manchester United', 'Atlético Madrid'), ('Manchester City', 'Internazionale'),
             ('Stade Rennais', 'Lyon'), ('Real Betis', 'Getafe')]
    found = run_script("return data.asked.map(n=>{const m=L.findMatch(n[0],n[1],Date.parse('2027-01-02T15:00Z'),data.ours);return m&&m.home;});",
                       {'asked': asked, 'ours': ours})
    assert found == ['Paris Saint-Germain', 'Paris FC', 'Man Utd', 'Man City', 'Rennes', None]


@needs_node
def test_page_shows_the_next_matchday_when_nothing_is_on():
    times = ['2027-01-01T20:00Z', '2027-01-05T19:00Z', '2027-01-05T20:00Z', '2027-01-06T20:00Z']
    shown = run_script("return L.shownMatches(data.map(t=>({kickoff_utc:t})),Date.parse('2027-01-02T12:00Z')).map(m=>m.kickoff_utc);", times)
    assert shown == times[:3]
    assert run_script("return [L.percent(0.001),L.percent(0.999),L.percent(0.5),L.feedDay(Date.parse('2027-01-02T02:00Z'))];") == ['<1%', '>99%', '50%', '20270101']


def test_started_matches_keep_their_prediction_from_before_kickoff(tmp_path):
    path = str(tmp_path / 'live.json')
    first = [live_page.live_match('2027-01-02 14:00', 'A', 'B', (0.2, 0.3, 0.5), (1.5, 0.9)), live_page.live_match('2027-01-03 14:00', 'C', 'D', (0.3, 0.3, 0.4), (1.2, 1.1))]
    live_page.write_live_data(path, first, NOW - pd.Timedelta(hours=4), 'x')
    changed = live_page.live_match('2027-01-03 14:00', 'C', 'D', (0.1, 0.3, 0.6), (1.9, 1.0))
    assert live_page.write_live_data(path, [changed], NOW, 'x') == [first[0], changed]
    assert live_page.write_live_data(path, [], NOW + pd.Timedelta(days=5), 'x') == []
    assert live_page.started_matches(str(tmp_path / 'none.json'), NOW) == []


def test_live_page_is_the_only_page_with_a_script(tmp_path):
    live_page.write_live_page(str(tmp_path))
    page = (tmp_path / 'live.html').read_text()
    assert page.count('<script') == 2 and 'src="live.js"' in page and '<noscript>' in page
    assert "script-src 'self'" in page and 'Content-Security-Policy' in page
    setup = json.loads(page.split('id="live-setup">')[1].split('</script>')[0])
    assert [c['feed'] for c in setup['competitions']] == ['eng.1', 'ita.1', 'esp.1', 'ger.1', 'fra.1', 'uefa.champions', 'uefa.europa']
    assert setup['competitions'][1]['data'] == 'serie-a/api/live.json' and setup['competitions'][0]['data'] == 'api/live.json'
    source = (tmp_path / 'live.js').read_text()
    assert 'innerHTML' not in source and 'document.write' not in source and 'eval(' not in source


def test_live_link_is_on_every_menu():
    assert 'href="live.html">Live</a>' in dashboard.nav_bar('index.html')
    assert 'href="../live.html">Live</a>' in dashboard.nav_bar('clubs/index.html', '../')
    assert '<a class="on" href="live.html">' in dashboard.nav_bar('live.html')
    assert 'href="../live.html">Live</a>' in uefa_main.nav_bar('champions-league', 'index.html')
    script = "import dashboard;print(dashboard.nav_bar('index.html'));print(dashboard.nav_bar('clubs/a.html','../'))"
    out = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True, check=True, env=dict(os.environ, EPLCAST_LEAGUE='serie-a')).stdout
    assert 'href="../live.html"' in out and 'href="../../live.html"' in out
