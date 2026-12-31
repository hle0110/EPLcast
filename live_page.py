import json
import os
import sys
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from dashboard import page_shell
from leagues import LEAGUES

HORIZON_DAYS = 15
KEEP_HOURS = 48
MODEL_PATH = os.path.join(ROOT, 'live_model.json')
SCRIPT_PATH = os.path.join(ROOT, 'live.js')
FEEDS = {'premier-league': 'eng.1', 'serie-a': 'ita.1', 'laliga': 'esp.1', 'bundesliga': 'ger.1', 'ligue-1': 'fra.1',
         'champions-league': 'uefa.champions', 'europa-league': 'uefa.europa'}
UEFA_NAMES = {'champions-league': 'Champions League', 'europa-league': 'Europa League'}
ALIASES = {'europa-league': {"Hapoel Be'er": 'H. Beer-Sheva', 'Union St.-Gilloise': 'Union SG'}}
POLICY = ("default-src 'none'; script-src 'self'; connect-src 'self' https://site.api.espn.com; style-src 'unsafe-inline'; "
          "img-src 'self' data:; base-uri 'none'; form-action 'none'")
STYLE = """<style>
.live-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 340px), 1fr)); gap: 12px; }
.live-card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; min-width: 0; }
.live-card.on { border-color: var(--accent); }
.live-top { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }
.live-top .muted { font-size: 13px; text-align: right; }
.live-teams { font-weight: 600; }
.live-clock { color: var(--accent); font-weight: 600; white-space: nowrap; }
.live-league { font-size: 14px; color: var(--muted); margin: 18px 0 8px; font-weight: 600; }
.live-table { border: 0; margin-top: 6px; }
.live-table th, .live-table td { padding: 4px 0 4px 8px; border-bottom: 0; font-size: 13px; }
.live-table td.team, .live-table th.team { padding-left: 0; white-space: normal; color: var(--muted); }
.live-table tr.strong td { font-weight: 600; color: var(--text); }
</style>"""


def live_match(kickoff, home, away, probabilities, goals):
    stamp = pd.Timestamp(kickoff)
    stamp = stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')
    away_win, draw, home_win = (round(float(p), 4) for p in probabilities)
    return {'kickoff_utc': stamp.strftime('%Y-%m-%dT%H:%MZ'), 'home': home, 'away': away, 'home_win': home_win, 'draw': draw,
            'away_win': away_win, 'expected_goals': {'home': round(float(goals[0]), 3), 'away': round(float(goals[1]), 3)}}


def started_matches(path, now):
    try:
        with open(path, encoding='utf-8') as handle:
            matches = json.load(handle)['matches']
        return [m for m in matches if now - pd.Timedelta(hours=KEEP_HOURS) <= pd.Timestamp(m['kickoff_utc']) <= now]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def write_live_data(path, matches, now, generated):
    fresh = {(m['home'], m['away']) for m in matches}
    kept = [m for m in started_matches(path, now) if (m['home'], m['away']) not in fresh]
    ordered = sorted(kept + matches, key=lambda m: (m['kickoff_utc'], m['home']))
    write_text(path, json.dumps({'generated': generated, 'matches': ordered}, indent=1, allow_nan=False) + '\n')
    return ordered


def write_text(path, text):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(text)


def competitions():
    rows = [(key, league['name'], league['folder']) for key, league in LEAGUES.items()]
    rows += [(key, name, key) for key, name in UEFA_NAMES.items()]
    return [{'name': name, 'feed': FEEDS[key], 'data': (folder + '/' if folder else '') + 'api/live.json',
             'aliases': ALIASES.get(key, {})} for key, name, folder in rows]


def build_live_page():
    with open(MODEL_PATH, encoding='utf-8') as handle:
        model = json.load(handle)
    setup = json.dumps({'model': model, 'competitions': competitions()}, ensure_ascii=True).replace('<', '\\u003c')
    body = f"""{STYLE}
<h1>Live</h1>
<p class="sub">Scores, live predictions and live odds for all seven competitions. Refreshes by itself every 30 seconds while matches are on.</p>
<noscript><p>This page needs JavaScript. The rest of the site works without it: see <a href="matches.html">Matches</a>.</p></noscript>
<p class="legend" id="live-stamp" role="status">Loading.</p>
<div id="live-board"></div>
<h2>How to read this</h2>
<div class="prose">
<p>The live prediction starts from our prediction before kick-off and updates it with the score, the minute and any red cards. It gives the
chance of each result after 90 minutes, including added time. On 4,034 past league matches it had not been fitted on, it picked the right
result 62% of the time at half-time and 78% after 75 minutes. It was not tested on Champions League or Europa League matches.</p>
<p>It does not see injuries, substitutions, possession or shots, and live odds usually do. The odds are shown for comparison only and are
not used in any of our predictions.</p>
<p>Scores and odds come from ESPN\u2019s public scoreboard, an unofficial source that can lag behind the match, be wrong or stop working.
Your browser contacts ESPN directly to load them.</p>
</div>
<script type="application/json" id="live-setup">{setup}</script>
<script src="live.js" defer></script>"""
    page = page_shell('EPLcast - live scores, predictions and odds', 'Live scores, live match predictions and live odds for the Premier League, '
                      'Serie A, La Liga, Bundesliga, Ligue 1, Champions League and Europa League.', body, 'live.html')
    return page.replace('<meta charset="utf-8">', f'<meta charset="utf-8">\n<meta http-equiv="Content-Security-Policy" content="{POLICY}">', 1)


def write_live_page(docs_dir):
    write_text(os.path.join(docs_dir, 'live.html'), build_live_page())
    with open(SCRIPT_PATH, encoding='utf-8') as handle:
        write_text(os.path.join(docs_dir, 'live.js'), handle.read())
