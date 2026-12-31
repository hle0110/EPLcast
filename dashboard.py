import datetime
import html
import os
import re
import unicodedata
from leagues import LEAGUE, LEAGUES
from insights import round_end_times, round_key

BASE_URL = "https://hle0110.github.io/EPLcast/"
SITE_URL = BASE_URL + (LEAGUE['folder'] + "/" if LEAGUE['folder'] else "")
SITE_NAME = "EPLcast"
FAVICON = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
           "%3Crect width='32' height='32' rx='7' fill='%23171a21'/%3E"
           "%3Crect x='6' y='8' width='5' height='18' rx='1' fill='%234ade80'/%3E"
           "%3Crect x='13.5' y='13' width='5' height='13' rx='1' fill='%2360a5fa'/%3E"
           "%3Crect x='21' y='18' width='5' height='8' rx='1' fill='%23f87171'/%3E%3C/svg%3E")

STYLES = """
:root {
  --bg: #0f1115;
  --card: #171a21;
  --line: #262b35;
  --text: #e8eaee;
  --muted: #9aa3b2;
  --accent: #4ade80;
  --warn: #f87171;
  --bar: #2b3240;
  --win: #22c55e;
  --draw: #eab308;
  --loss: #ef4444;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 32px 20px 64px;
  background: var(--bg);
  color: var(--text);
  font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.wrap { max-width: 1080px; margin: 0 auto; }
h1 { font-size: 26px; margin: 0 0 6px; letter-spacing: -0.01em; }
h2 { font-size: 17px; margin: 40px 0 12px; }
.sub { color: var(--muted); margin: 0 0 28px; font-size: 14px; }
.cards { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 28px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; flex: 1 1 170px; }
.card .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }
.card .value { font-size: 22px; font-weight: 600; margin-top: 4px; }
@media (max-width: 760px) { .card { flex-basis: 140px; padding: 10px 12px; } .card .value { font-size: 18px; } }
table { width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
th, td { padding: 9px 11px; text-align: right; border-bottom: 1px solid var(--line); font-variant-numeric: tabular-nums; }
th { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; white-space: nowrap; }
th.team, td.team { text-align: left; white-space: nowrap; }
th.group { border-left: 1px solid var(--line); }
td.group { border-left: 1px solid var(--line); }
td.rank { color: var(--muted); width: 38px; }
td.finish { white-space: nowrap; }
tbody tr:last-child td { border-bottom: none; }
tr.ucl td.finish { color: var(--accent); font-weight: 600; }
tr.drop td.finish { color: var(--warn); font-weight: 600; }
.form { display: inline-flex; gap: 3px; }
.form i { width: 16px; height: 16px; border-radius: 3px; font-style: normal; font-size: 11px; line-height: 16px; text-align: center; color: #0f1115; font-weight: 700; }
.form i.W { background: var(--win); }
.form i.D { background: var(--draw); }
.form i.L { background: var(--loss); }
.move { font-size: 12px; color: var(--muted); }
.legend { color: var(--muted); font-size: 13px; margin-top: 14px; }
.chart { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 18px 16px 10px; }
.chart svg { width: 100%; height: auto; display: block; }
.keys { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; font-size: 13px; color: var(--muted); }
.keys span { display: inline-flex; align-items: center; gap: 6px; }
.keys b { width: 18px; height: 3px; border-radius: 2px; display: inline-block; }
.footer { color: var(--muted); font-size: 13px; margin-top: 36px; border-top: 1px solid var(--line); padding-top: 16px; }
.footer a { color: var(--text); }
a { color: inherit; }
td.team a { text-decoration: none; }
td.team a:hover { text-decoration: underline; }
.nav { display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 26px; }
.nav a { color: var(--muted); text-decoration: none; padding: 6px 12px; border: 1px solid var(--line); border-radius: 999px; font-size: 13px; }
.nav a.on, .nav a:hover { color: var(--text); background: var(--card); }
.scroll { overflow-x: auto; }
@media (max-width: 760px) { .sticky table { overflow: visible; } .sticky td.team, .sticky th.team { position: sticky; left: 0; background: var(--card); z-index: 1; white-space: normal; max-width: 130px; } }
.heat td { padding: 6px 4px; font-size: 11px; text-align: center; min-width: 26px; }
.heat th { padding: 6px 4px; text-align: center; }
.heat td.team { text-align: left; font-size: 13px; padding-left: 11px; }
.prob3 { display: flex; height: 8px; border-radius: 4px; overflow: hidden; margin-top: 6px; min-width: 120px; }
.prob3 b { display: block; height: 100%; }
.bar-label { color: var(--muted); font-size: 11px; margin-top: 6px; }
.bar-label + .prob3 { margin-top: 2px; }
.book { color: var(--muted); font-size: 12px; }
.muted { color: var(--muted); }
.stake { font-size: 13px; color: var(--muted); }
@media (max-width: 640px) {
.fixtures thead { display: none; }
.fixtures table, .fixtures tbody { display: block; }
.fixtures tr { display: grid; grid-template-columns: repeat(3, 1fr); border-bottom: 1px solid var(--line); padding: 6px 0; }
.fixtures td { border: 0; text-align: center; }
.fixtures td.team { grid-column: 1 / -1; text-align: left; white-space: normal; padding-top: 2px; padding-bottom: 2px; }
.fixtures td:nth-child(n+3)::before { display: block; color: var(--muted); font-size: 11px; text-transform: uppercase; }
.fixtures td:nth-child(3)::before { content: "Home"; }
.fixtures td:nth-child(4)::before { content: "Draw"; }
.fixtures td:nth-child(5)::before { content: "Away"; }
.fixtures .prob3 { min-width: 0; }
}
.posbar { display: flex; align-items: flex-end; gap: 3px; height: 120px; background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 12px 0; }
.posbar div { flex: 1; background: var(--accent); border-radius: 2px 2px 0 0; min-height: 1px; }
.posbar div.mid { background: #60a5fa; }
.posbar div.low { background: var(--warn); }
.poslabels { display: flex; gap: 3px; padding: 4px 12px 0; font-size: 11px; color: var(--muted); }
.poslabels span { flex: 1; text-align: center; }
.prose { max-width: 760px; }
table.track td.team, table.track th { white-space: normal; min-width: 0; }
.prose p, .prose li { color: var(--text); }
@media (max-width: 760px) {
  body { padding: 20px 12px 48px; }
  th.hide, td.hide { display: none; }
  table.track td, table.track th { padding-left: 6px; padding-right: 6px; font-size: 13px; }
}
"""

LINE_COLOURS = ['#60a5fa', '#f472b6', '#facc15', '#4ade80', '#fb923c', '#a78bfa']
LIVE_PAGE = 'live.html'
UEFA_LINKS = [('champions-league', 'Champions League'), ('europa-league', 'Europa League')]
NAV_ITEMS = [('index.html', 'Table'), ('matches.html', 'Matches'), ('clubs/index.html', 'Clubs'),
             ('accuracy.html', 'Accuracy'), ('methodology.html', 'Method')]


def club_slug(team):
    plain = unicodedata.normalize('NFKD', str(team)).encode('ascii', 'ignore').decode('ascii')
    return re.sub(r'[^a-z0-9]+', '-', plain.lower()).strip('-')


def club_link(team, prefix=''):
    return f'<a href="{prefix}clubs/{club_slug(team)}.html">{html.escape(str(team))}</a>'


def league_links(league=LEAGUE):
    up = '../' if league['folder'] else ''
    return [(up + (other['folder'] + '/' if other['folder'] else '') + 'index.html', other['name'])
            for key, other in LEAGUES.items() if key != league['key']] + [
        (up + folder + '/index.html', name) for folder, name in UEFA_LINKS]


def nav_bar(current, prefix=''):
    links = []
    for path, label in NAV_ITEMS:
        css = ' class="on"' if path == current else ''
        links.append(f'<a{css} href="{prefix}{path}">{label}</a>')
    up = '../' if LEAGUE['folder'] else ''
    css = ' class="on"' if current == LIVE_PAGE else ''
    links.insert(2, f'<a{css} href="{prefix}{up}{LIVE_PAGE}">Live</a>')
    links.extend(f'<a href="{prefix}{path}">{label}</a>' for path, label in league_links())
    return f'<nav class="nav">{"".join(links)}</nav>'


def page_shell(title, description, body, current, prefix=''):
    url = SITE_URL + current
    safe_title = html.escape(title)
    safe_description = html.escape(description)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<meta name="description" content="{safe_description}">
<link rel="canonical" href="{url}">
<meta property="og:site_name" content="{SITE_NAME}">
<meta property="og:type" content="website">
<meta property="og:title" content="{safe_title}">
<meta property="og:description" content="{safe_description}">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{BASE_URL}og-image.png">
<meta property="og:image:width" content="1280">
<meta property="og:image:height" content="640">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="{BASE_URL}og-image.png">
<link rel="icon" href="{FAVICON}">
<meta name="twitter:title" content="{safe_title}">
<meta name="twitter:description" content="{safe_description}">
<style>{STYLES}</style>
</head>
<body>
<div class="wrap">
{nav_bar(current, prefix)}
{body}
<div class="footer">
Built by <a href="https://github.com/hle0110/EPLcast">EPLcast</a>. Match data from football-data.co.uk, fixture dates from fixturedownload.com.
Data as JSON: <a href="{prefix}api/projection.json">projection</a>, <a href="{prefix}api/fixtures.json">fixtures</a>, <a href="{prefix}api/accuracy.json">accuracy</a>.
<a href="{BASE_URL}status.html">Update status</a>.
Predictions are statistical estimates, not betting advice.
</div>
</div>
</body>
</html>
"""


def _pct(value):
    return f"{value * 100:.0f}%" if value >= 0.005 else "-"


def _bar(value):
    return round(min(max(value, 0.0), 1.0) * 100)


def _goal_diff(value):
    return "0.0" if abs(value) < 0.05 else f"{value:+.1f}"


def _season_label(season):
    return f"{season}-{str(season + 1)[-2:]}"


def _format_date(timestamp):
    return timestamp.strftime('%-d %B %Y') if hasattr(timestamp, 'strftime') else str(timestamp)


def _form_cell(marks):
    if not marks:
        return '<span class="form"></span>'
    pills = ''.join(f'<i class="{m}">{m}</i>' for m in marks)
    return f'<span class="form">{pills}</span>'


def _movement(projected_rank, actual_position):
    if actual_position is None:
        return ''
    delta = actual_position - projected_rank
    if delta == 0:
        return '<span class="move">=</span>'
    arrow = '&#9650;' if delta > 0 else '&#9660;'
    colour = 'var(--accent)' if delta > 0 else 'var(--warn)'
    return f'<span class="move" style="color:{colour}">{arrow}{abs(delta)}</span>'


def race_chart(history, season, column='TitleProb', heading='Title race', legend='Probability of winning the league, recorded after each update.', threshold=0.01):
    if history is None or len(history) == 0:
        return ''
    frame = history[history['season'] == season]
    dates = sorted(frame['recorded_on'].unique())
    if len(dates) < 2:
        return ''

    latest = frame[frame['recorded_on'] == dates[-1]].sort_values(column, ascending=False)
    teams = [t for t in latest['Team'].head(len(LINE_COLOURS)) if latest[latest['Team'] == t][column].iloc[0] > threshold]
    if not teams:
        return ''

    width, height = 720, 250
    pad_left, pad_right, pad_top, pad_bottom = 42, 14, 14, 30
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    def x_of(index):
        if len(dates) == 1:
            return pad_left + plot_w / 2
        return pad_left + plot_w * index / (len(dates) - 1)

    def y_of(prob):
        return pad_top + plot_h * (1 - min(max(prob, 0.0), 1.0))

    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img">']
    for tick in [0, 25, 50, 75, 100]:
        y = y_of(tick / 100)
        parts.append(f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" y2="{y:.1f}" stroke="#262b35" stroke-width="1"/>')
        parts.append(f'<text x="{pad_left - 8}" y="{y + 4:.1f}" fill="#9aa3b2" font-size="11" text-anchor="end">{tick}%</text>')

    for label_index in (0, len(dates) - 1):
        label = dates[label_index][5:]
        anchor = 'start' if label_index == 0 else 'end'
        parts.append(f'<text x="{x_of(label_index):.1f}" y="{height - 8}" fill="#9aa3b2" font-size="11" text-anchor="{anchor}">{html.escape(label)}</text>')

    keys = []
    for position, team in enumerate(teams):
        colour = LINE_COLOURS[position % len(LINE_COLOURS)]
        points = []
        for index, date in enumerate(dates):
            row = frame[(frame['recorded_on'] == date) & (frame['Team'] == team)]
            if len(row) == 0:
                continue
            points.append(f'{x_of(index):.1f},{y_of(float(row[column].iloc[0])):.1f}')
        if len(points) < 2:
            continue
        parts.append(f'<polyline fill="none" stroke="{colour}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" points="{" ".join(points)}"/>')
        keys.append(f'<span><b style="background:{colour}"></b>{html.escape(str(team))}</span>')

    parts.append('</svg>')
    if not keys:
        return ''
    return (f'<h2>{heading}</h2><div class="chart">{"".join(parts)}'
            f'<div class="keys">{"".join(keys)}</div></div>'
            f'<p class="legend">{legend}</p>')


def _outcome_label(code, home, away):
    return html.escape(str(home)) if code == 2 else (html.escape(str(away)) if code == 0 else 'Draw')


def _yes_no(value):
    if value is None:
        return '-'
    return '<span style="color:var(--accent)">yes</span>' if value else '<span style="color:var(--warn)">no</span>'


def track_record_verdict(live, gap=None):
    if not live:
        return ''
    if live.get('book_log_loss') is None:
        return f'<p>The model has predicted {live["matches"]} matches before kick-off. Bookmaker odds are missing for some of them, so there is no comparison yet.</p>'
    model, book = live['log_loss'], live['book_log_loss']
    accuracy_note = (f'Both picked the right result {live["accuracy"] * 100:.1f}% of the time.' if live['accuracy'] == live['book_accuracy']
                     else f'Correct picks: model {live["accuracy"] * 100:.1f}%, bookmakers {live["book_accuracy"] * 100:.1f}%.')
    if book < model:
        lead = (f'<strong>Bookmakers are ahead on the live record.</strong> Over {live["matches"]} matches their log loss is '
                f'{book:.3f} against the model\u2019s {model:.3f} (lower is better).')
    elif model < book:
        lead = (f'<strong>The model is ahead on the live record.</strong> Over {live["matches"]} matches its log loss is '
                f'{model:.3f} against the bookmakers\u2019 {book:.3f} (lower is better).')
    else:
        lead = f'<strong>The model and bookmakers are level</strong> on log loss over {live["matches"]} matches.'
    caution = ''
    if gap is not None and not gap['firm']:
        caution = (f'<p><strong>Sample too small for a firm conclusion.</strong> The log loss gap of {abs(gap["gap"]):.3f} is inside '
                   f'the \u00b1{gap["margin"]:.3f} range that chance alone could produce over {gap["matches"]} matches, so either side '
                   'could be ahead after more rounds.</p>')
    elif gap is not None:
        caution = (f'<p class="legend">The gap of {abs(gap["gap"]):.3f} is larger than the \u00b1{gap["margin"]:.3f} '
                   f'that chance alone would usually produce over {gap["matches"]} matches.</p>')
    return f'<p>{lead} {accuracy_note}</p>{caution}'


def track_record_chart(cumulative):
    rows = [r for r in cumulative if r['book_log_loss'] is not None]
    if len(rows) < 2:
        return ''
    width, height = 720, 220
    pad_left, pad_right, pad_top, pad_bottom = 46, 14, 14, 30
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    values = [r['log_loss'] for r in rows] + [r['book_log_loss'] for r in rows]
    low = min(values) - 0.02
    high = max(values) + 0.02

    def x_of(index):
        return pad_left + plot_w * index / (len(rows) - 1)

    def y_of(value):
        return pad_top + plot_h * (high - value) / (high - low)

    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img">']
    for i in range(5):
        value = low + (high - low) * i / 4
        y = y_of(value)
        parts.append(f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" y2="{y:.1f}" stroke="#262b35" stroke-width="1"/>')
        parts.append(f'<text x="{pad_left - 8}" y="{y + 4:.1f}" fill="#9aa3b2" font-size="11" text-anchor="end">{value:.2f}</text>')
    several = len({row.get('season') for row in rows}) > 1
    for index, row in enumerate(rows):
        label = f'R{row["round"]}' if row['round'] is not None else '-'
        if several:
            label = f'{str(row.get("season"))[-2:]} {label}'
        parts.append(f'<text x="{x_of(index):.1f}" y="{height - 8}" fill="#9aa3b2" font-size="11" text-anchor="middle">{label}</text>')
    keys = []
    for key, name, colour in (('log_loss', 'Model', LINE_COLOURS[0]), ('book_log_loss', 'Bookmakers', LINE_COLOURS[1])):
        points = ' '.join(f'{x_of(i):.1f},{y_of(r[key]):.1f}' for i, r in enumerate(rows))
        parts.append(f'<polyline fill="none" stroke="{colour}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" points="{points}"/>')
        keys.append(f'<span><b style="background:{colour}"></b>{name}</span>')
    parts.append('</svg>')
    return (f'<div class="chart">{"".join(parts)}<div class="keys">{"".join(keys)}</div></div>'
            '<p class="legend">Running log loss after each round, over every match scored so far. Lower is better.</p>')


def track_record_table(records):
    if not records:
        return ''
    rows = []
    ends = round_end_times(records)
    for r in sorted(records, key=lambda item: (ends[round_key(item)], round_key(item), item['kickoff'], item['home']), reverse=True):
        p_away, p_draw, p_home = r['p']
        book = _outcome_label(r['book_pick'], r['home'], r['away']) if r['book_pick'] is not None else '-'
        rows.append(f'<tr><td class="rank">{r["round"] if r["round"] is not None else "-"}</td>'
                    f'<td class="team">{html.escape(str(r["home"]))} v {html.escape(str(r["away"]))}</td>'
                    f'<td class="team hide">{_outcome_label(r["model_pick"], r["home"], r["away"])}</td>'
                    f'<td class="hide">{p_home * 100:.0f}%</td><td class="hide">{p_draw * 100:.0f}%</td>'
                    f'<td class="hide">{p_away * 100:.0f}%</td><td class="team group hide">{book}</td>'
                    f'<td class="team group">{r["score"]} {_outcome_label(r["result"], r["home"], r["away"])}</td>'
                    f'<td>{_yes_no(r["model_correct"])}</td><td>{_yes_no(r["book_correct"])}</td></tr>')
    return ('<div class="scroll"><table class="track"><thead><tr><th class="rank">Rd</th><th class="team">Match</th><th class="team hide">Model pick</th>'
            '<th class="hide">Home</th><th class="hide">Draw</th><th class="hide">Away</th>'
            '<th class="team group hide">Bookmaker pick</th><th class="team group">Result</th>'
            f'<th>Model right</th><th>Book right</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            '<p class="legend">Model right and Book right: whether each side\u2019s most likely result happened. On a phone the '
            'probability and pick columns are hidden; the Accuracy page on a wider screen shows them all.</p>')


LOG_LOSS_NOTE = ('Log loss measures how much probability a forecast gave to what actually happened: lower is better, '
                 'and guessing a third for every result scores about 1.10.')
TRACK_RECORD_NOTE = ('Each model prediction is the last one saved before kick-off, which can be up to about a week earlier. '
                     'Bookmaker figures use average closing odds, set at kick-off with the margin removed, so they include later '
                     'team news. Log loss rewards honest probabilities and punishes confident misses.')


def track_record_section(live, records, cumulative, recent_rounds=2, prefix='', gap=None):
    heading = '<h2 id="track-record">Live track record</h2>'
    if not live:
        return (heading + '<p class="muted">Live tracking has started. Scores appear here once the first predicted matches are played.</p>')
    book_acc = f'{live["book_accuracy"] * 100:.1f}%' if live.get('book_accuracy') is not None else '-'
    book_loss = f'{live["book_log_loss"]:.3f}' if live.get('book_log_loss') is not None else '-'
    cards = ('<div class="cards">'
             f'<div class="card"><div class="label">Model</div><div class="value">{live["accuracy"] * 100:.1f}%</div>'
             f'<div class="label">log loss {live["log_loss"]:.3f}</div></div>'
             f'<div class="card"><div class="label">Bookmakers</div><div class="value">{book_acc}</div>'
             f'<div class="label">log loss {book_loss}</div></div>'
             f'<div class="card"><div class="label">Matches scored</div><div class="value">{live["matches"]}</div>'
             f'<div class="label">since {html.escape(str(live["first"]))}</div></div></div>')
    shown = records
    if recent_rounds:
        ends = round_end_times([r for r in records if r['round'] is not None])
        latest = set(sorted(ends, key=lambda item: (ends[item], item))[-recent_rounds:])
        shown = [r for r in records if round_key(r) in latest] or records
    more = (f'<p class="legend">Latest {recent_rounds} rounds shown. The full round-by-round record and the long-run backtest are on the '
            f'<a href="{prefix}accuracy.html#track-record">Accuracy page</a>.</p>') if recent_rounds else ''
    return (heading + cards + f'<p class="legend">{LOG_LOSS_NOTE}</p>' + track_record_verdict(live, gap)
            + track_record_chart(cumulative) + track_record_table(shown) + more
            + f'<p class="legend">{TRACK_RECORD_NOTE}</p>')


def _main_table(projection, headline_season, standings, form):
    headline = projection[projection['Season'] == headline_season]
    team_count = len(headline)
    projected = {str(r['Team']): r for r in headline.to_dict('records')}

    if standings is None:
        order = [(int(r['Rank']), str(r['Team'])) for r in headline.to_dict('records')]
        live = {}
    else:
        order = [(int(r.Position), str(r.Team)) for r in standings.itertuples()]
        live = {str(r.Team): r for r in standings.itertuples()}

    header = ['<tr><th class="rank"></th><th class="team">Team</th>']
    if live:
        header.append('<th class="hide">Form</th><th>Pl</th><th>Pts</th><th class="hide">GD</th>')
    header.append('<th class="group">Proj</th><th>Finish</th>')
    playoff = 'PlayoffProb' in headline.columns
    header.append('<th class="group">Title</th><th>Top 4</th><th>Rel</th>' + ('<th>Play-off</th>' if playoff else '') + '</tr>')

    rows = []
    for position, team in order:
        record = projected.get(team)
        if record is None:
            continue
        finish = int(record['Rank'])
        if finish <= 4:
            row_class = 'ucl'
        elif finish > team_count - LEAGUE['direct_relegation']:
            row_class = 'drop'
        else:
            row_class = ''
        cells = [f'<tr class="{row_class}"><td class="rank">{position}</td>',
                 f'<td class="team">{club_link(team)}</td>']
        if live:
            stat = live[team]
            cells.append(f'<td class="hide">{_form_cell((form or {}).get(team))}</td>')
            cells.append(f'<td>{int(stat.Played)}</td>')
            cells.append(f'<td><strong>{int(stat.Points)}</strong></td>')
            cells.append(f'<td class="hide">{int(stat.GoalDiff):+d}</td>')
        cells.append(f'<td class="group">{record["Points"]:.1f}</td>')
        cells.append(f'<td class="finish">{finish}{_movement(finish, position if live else None)}</td>')
        for key in ['TitleProb', 'Top4Prob', 'RelegationProb'] + (['PlayoffProb'] if playoff else []):
            value = record[key]
            css = 'class="group"' if key == 'TitleProb' else ''
            cells.append(f'<td {css} style="background:linear-gradient(to left, var(--bar) {_bar(value)}%, transparent {_bar(value)}%)">{_pct(value)}</td>')
        cells.append('</tr>')
        rows.append(''.join(cells))

    return f'<div class="scroll sticky"><table><thead>{"".join(header)}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def _future_block(projection, headline_season):
    later = sorted(s for s in projection['Season'].unique() if s > headline_season)
    if not later:
        return ''
    season = later[0]
    block = projection[projection['Season'] == season].head(6)
    rows = []
    for record in block.to_dict('records'):
        rows.append(
            f'<tr><td class="rank">{int(record["Rank"])}</td>'
            f'<td class="team">{club_link(record["Team"])}</td>'
            f'<td>{record["Points"]:.1f}</td>'
            f'<td>{_pct(record["TitleProb"])}</td>'
            f'<td>{_pct(record["Top4Prob"])}</td></tr>'
        )
    return (f'<h2>{_season_label(season)} outlook</h2><div class="scroll"><table><thead>'
            f'<tr><th class="rank"></th><th class="team">Team</th><th>Pts</th><th>Title</th><th>Top 4</th></tr>'
            f'</thead><tbody>{"".join(rows)}</tbody></table></div>')


HEAT_RGB = (74, 222, 128)
HEAT_CARD_RGB = (0x17, 0x1a, 0x21)
HEAT_LIGHT = (0xe8, 0xea, 0xee)
HEAT_DARK = (0x0f, 0x11, 0x15)


def _relative_luminance(rgb):
    channels = [c / 255 for c in rgb]
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast(a, b):
    la, lb = sorted([_relative_luminance(a), _relative_luminance(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _heat_background(alpha):
    return tuple(round(alpha * g + (1 - alpha) * c) for g, c in zip(HEAT_RGB, HEAT_CARD_RGB))


def _heat_text_rgb(alpha):
    background = _heat_background(alpha)
    return HEAT_LIGHT if _contrast(HEAT_LIGHT, background) >= _contrast(HEAT_DARK, background) else HEAT_DARK


def heat_contrast(alpha):
    return _contrast(_heat_text_rgb(alpha), _heat_background(alpha))


READABLE_ALPHAS = [step / 100 for step in range(101) if heat_contrast(step / 100) >= 4.5]


def readable_alpha(alpha):
    return min(READABLE_ALPHAS, key=lambda candidate: abs(candidate - alpha))


def heat_cell_text(alpha):
    return '#%02x%02x%02x' % _heat_text_rgb(alpha)


def position_heatmap(positions, projection, season, prefix=''):
    if positions is None or len(positions) == 0:
        return ''
    order = projection[projection['Season'] == season].sort_values('Rank')['Team'].tolist()
    frame = positions.set_index('Team')
    columns = [c for c in frame.columns if c.isdigit()]
    header = '<tr><th class="team">Team</th>' + ''.join(f'<th>{c}</th>' for c in columns) + '</tr>'
    rows = []
    for team in order:
        if team not in frame.index:
            continue
        cells = [f'<td class="team">{club_link(team, prefix)}</td>']
        for column in columns:
            value = float(frame.loc[team, column])
            alpha = readable_alpha(min(1.0, value * 2.5))
            text = f'{value * 100:.0f}' if value >= 0.005 else ''
            cells.append(f'<td style="background:rgba(74,222,128,{alpha:.2f});color:{heat_cell_text(alpha)}">{text}</td>')
        rows.append('<tr>' + ''.join(cells) + '</tr>')
    return (f'<h2>Where each club finishes</h2><div class="scroll"><table class="heat"><thead>{header}</thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="legend">Percentage of simulations in which each club finishes in each position. Blank means under 0.5%.</p>')


def build_page(projection, headline_season, meta):
    standings = meta.get('standings')
    form = meta.get('form')
    history = meta.get('history')

    played_card = f"{meta['played']} / {meta['total']}" if meta['played'] else "not started"
    updated_card = (f'<div class="card"><div class="label">Page updated</div><div class="value">{_format_date(datetime.date.fromisoformat(meta["generated"]))}</div></div>'
                    if meta.get('generated') else '')
    table_html = _main_table(projection, headline_season, standings, form)
    charts = ''.join([
        race_chart(history, headline_season),
        race_chart(history, headline_season, 'Top4Prob', 'Top four race',
                   'Probability of a top four finish for the clubs nearest the line, recorded after each update.', 0.05),
        race_chart(history, headline_season, 'RelegationProb', 'Relegation fight',
                   f'Probability of finishing in the bottom {"two" if LEAGUE["direct_relegation"] == 2 else "three"}, recorded after each update.', 0.05),
        race_chart(history, headline_season, 'PlayoffProb', 'Relegation play-off place',
                   'Probability of finishing in the play-off place, recorded after each update.', 0.05) if LEAGUE['playoff'] else '',
    ])
    heatmap_html = position_heatmap(meta.get('positions'), projection, headline_season)
    future_html = '' if meta.get('complete') else _future_block(projection, headline_season)
    note = ('Ordered by the live table. Proj is the projected final points total and Finish the projected '
            'position, with the arrow showing the expected move from where each club sits now. '
            'Select a club for its own page.') if standings is not None else (
            'Projected points are the average across every simulation.')
    if LEAGUE['playoff']:
        note += (' Rel is direct relegation. Play-off is the chance of finishing one place higher, which means a two-leg tie '
                 'against a second-division club; its result is not predicted.')
    label = _season_label(headline_season)
    leader = projection[projection['Season'] == headline_season].sort_values('TitleProb', ascending=False).iloc[0]
    description = (f"{label} {LEAGUE['name']} projection: {leader['Team']} {leader['TitleProb'] * 100:.0f}% to win the title. "
                   f"Every remaining fixture simulated {meta['simulations']:,} times.")

    body = f"""<h1>{LEAGUE['heading_prefix']}{label} {"final" if meta.get("complete") else "projected"} table</h1>
<p class="sub">{html.escape(meta['status_line'])}</p>

<div class="cards">
  <div class="card"><div class="label">Matches played</div><div class="value">{played_card}</div></div>
  <div class="card"><div class="label">Simulations</div><div class="value">{meta['simulations']:,}</div></div>
  <div class="card"><div class="label">Model accuracy</div><div class="value">{meta['accuracy']}</div></div>
  <div class="card"><div class="label">Latest result</div><div class="value">{_format_date(meta['last_match_date'])}</div></div>
  {updated_card}
</div>

<p class="legend"><strong>How to read this.</strong> Points already won are real. Every percentage is the share of
{meta['simulations']:,} simulated seasons in which it happened, so 30% means about 3 seasons in 10. These are model estimates,
not certainties, and they change after every round as real results come in.</p>

{table_html}
<p class="legend">{note}</p>

{track_record_section(meta.get('live_score'), meta.get('live_records') or [], meta.get('live_cumulative') or [], gap=meta.get('live_gap'))}

{charts}

{heatmap_html}

{future_html}"""
    return page_shell(f"{LEAGUE['title_prefix']} - {label} projection", description, body, 'index.html')


def write_dashboard(projection, headline_season, meta, path):
    page = build_page(projection, headline_season, meta)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(page)
    return path
