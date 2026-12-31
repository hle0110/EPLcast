import datetime
import html
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uefa_model as um
from uefa_data import DOMESTIC_PATH, MATCHES_PATH, current_season
from dashboard import STYLES, FAVICON, BASE_URL, SITE_NAME, _pct
from leagues import LEAGUES
from club_names import match_names
from live_page import HORIZON_DAYS, live_match, write_live_data

N_SIMULATIONS = 5000
LOG_HORIZON_DAYS = 8
SMALL_SAMPLE = 100
STALE_DAYS = 3
MAX_STALE = 2
HELD_OUT_FROM = 2022
SAFE_SPELLING_SCORE = 0.95
TIME_ZONE = 'Europe/Paris'
TIME_LABEL = 'Central European time'
COMPETITIONS = {
    'champions-league': {'name': 'Champions League', 'folder': 'champions-league'},
    'europa-league': {'name': 'Europa League', 'folder': 'europa-league'},
}
LOG_COLUMNS = ['predicted_on', 'season', 'round', 'kickoff_utc', 'home_team_name', 'away_team_name', 'p_home', 'p_draw', 'p_away']
ON = ' class="on"'
NAV_ITEMS = [('index.html', 'Table'), ('matches.html', 'Matches'), ('methodology.html', 'Method')]
STAGE_NAMES = {'playoff': 'Knockout play-offs', 'round16': 'Round of 16', 'quarter': 'Quarter-finals',
               'semi': 'Semi-finals', 'final': 'Final'}


def season_label(season):
    return f"{season}-{(season + 1) % 100:02d}"


def kickoff_text(value):
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp
    return stamp.tz_convert(TIME_ZONE).strftime('%a %-d %b, %H:%M')


def nav_bar(key, current):
    links = [f'<a{ON if path == current else ""} href="{path}">{label}</a>' for path, label in NAV_ITEMS]
    links.insert(2, '<a href="../live.html">Live</a>')
    for other in LEAGUES.values():
        links.append(f'<a href="../{other["folder"] + "/" if other["folder"] else ""}index.html">{other["name"]}</a>')
    for other_key, other in COMPETITIONS.items():
        if other_key != key:
            links.append(f'<a href="../{other["folder"]}/index.html">{other["name"]}</a>')
    return f'<nav class="nav">{"".join(links)}</nav>'


def page_shell(key, title, description, body, current):
    url = f"{BASE_URL}{COMPETITIONS[key]['folder']}/{current}"
    safe_title, safe_description = html.escape(title), html.escape(description)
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
{nav_bar(key, current)}
{body}
<div class="footer">
Built by <a href="https://github.com/hle0110/EPLcast">EPLcast</a>. Domestic results from football-data.co.uk, UEFA fixtures and results from fixturedownload.com.
Data as JSON: <a href="api/projection.json">projection</a>, <a href="api/fixtures.json">fixtures</a>.
<a href="{BASE_URL}status.html">Update status</a>.
Predictions are statistical estimates, not betting advice.
</div>
</div>
</body>
</html>
"""


def choose_season(matches, competition, today=None):
    for season in range(current_season(today), current_season(today) - 2, -1):
        frame = matches[(matches['competition'] == competition) & (matches['season'] == season)]
        league = frame[frame['round'] <= um.LEAGUE_PHASE_ROUNDS]
        teams = set(league['home']) | set(league['away'])
        if len(teams) == um.LEAGUE_PHASE_TEAMS and len(league) == um.LEAGUE_PHASE_TEAMS * um.LEAGUE_PHASE_ROUNDS // 2:
            return season, frame.reset_index(drop=True)
        print(f"::warning::{competition} {season_label(season)} league phase not complete in the feed "
              f"({len(teams)} clubs, {len(league)} fixtures)")
    return None, None


def stale_results(frame, now, lag_days=STALE_DAYS):
    kick = pd.to_datetime(frame['kickoff_utc'], utc=True)
    return int(((kick < now - pd.Timedelta(days=lag_days)) & frame['hg'].isna()).sum())


def held_out_scores(history):
    rows = []
    for season in sorted(set(history['season'])):
        if season < HELD_OUT_FROM:
            continue
        train = history[history['season'] < season]
        test = history[history['season'] == season]
        probs = um.outcome_probabilities(um.fit_goal_model(train), test['diff'], test['neutral'])
        outcome = np.where(test['hg'] > test['ag'], 2, np.where(test['hg'] == test['ag'], 1, 0))
        rows.append(pd.DataFrame({'competition': test['competition'].values, 'season': season,
                                  'loss': -np.log(probs[np.arange(len(test)), outcome]), 'hit': probs.argmax(1) == outcome,
                                  'home': outcome == 2}))
    return pd.concat(rows, ignore_index=True)


def live_record(log, frame, season):
    results = {(int(r.round), r.home, r.away): (r.hg, r.ag) for r in frame.dropna(subset=['hg', 'ag']).itertuples()}
    hits, losses = [], []
    for row in log[log['season'] == season].itertuples():
        score = results.get((int(row.round), row.home_team_name, row.away_team_name))
        if score is None:
            continue
        probs = np.array([row.p_away, row.p_draw, row.p_home], dtype=float)
        probs = probs / probs.sum()
        outcome = 2 if score[0] > score[1] else 1 if score[0] == score[1] else 0
        hits.append(probs.argmax() == outcome)
        losses.append(-np.log(max(probs[outcome], 1e-12)))
    if not hits:
        return None
    return {'matches': len(hits), 'accuracy': float(np.mean(hits)), 'log_loss': float(np.mean(losses))}


def live_section(live):
    if live is None:
        return '<h2>Live record</h2><p class="muted">No saved prediction has a result yet.</p>'
    warning = ' Sample too small for a firm conclusion.' if live['matches'] < SMALL_SAMPLE else ''
    noun = 'match' if live['matches'] == 1 else 'matches'
    return (f'<h2>Live record</h2><p>{live["matches"]} {noun} predicted before kick-off and since played: the right result '
            f'{live["accuracy"] * 100:.1f}% of the time, log loss {live["log_loss"]:.3f}.{warning}</p>')


def upcoming(frame, now, horizon_days=LOG_HORIZON_DAYS):
    future = frame[frame['hg'].isna()].copy()
    future['kick'] = pd.to_datetime(future['kickoff_utc'], utc=True)
    future = future[future['kick'] > now]
    if len(future) == 0:
        return future
    next_round = future.loc[future['kick'].idxmin(), 'round']
    chosen = (future['round'] == next_round) | (future['kick'] <= now + pd.Timedelta(days=horizon_days))
    return future[chosen].sort_values(['kick', 'home'], kind='mergesort')


def update_log(rows, path, today):
    fresh = pd.DataFrame(rows, columns=LOG_COLUMNS)
    existing = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=LOG_COLUMNS)
    key = ['season', 'round', 'home_team_name', 'away_team_name']
    if len(fresh):
        old = existing.set_index(key)
        for i, row in fresh.iterrows():
            k = tuple(row[c] for c in key)
            if k in old.index:
                before = old.loc[k]
                if all(round(float(before[c]), 4) == round(float(row[c]), 4) for c in ('p_home', 'p_draw', 'p_away')):
                    fresh.at[i, 'predicted_on'] = before['predicted_on']
        keys = set(map(tuple, fresh[key].astype(str).values))
        existing = existing[[tuple(map(str, k)) not in keys for k in existing[key].values]]
    combined = pd.concat([existing, fresh], ignore_index=True) if len(existing) else fresh
    combined = combined.sort_values(['season', 'kickoff_utc', 'home_team_name'], kind='mergesort').reset_index(drop=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    combined.to_csv(path, index=False)
    return combined


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in list(value)]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if np.isnan(number) or np.isinf(number) else round(number, 4)
    return value


def probability_bar(p_home, p_draw, p_away):
    return (f'<div class="prob3"><b style="width:{p_home * 100:.1f}%;background:var(--win)"></b>'
            f'<b style="width:{p_draw * 100:.1f}%;background:var(--draw)"></b>'
            f'<b style="width:{p_away * 100:.1f}%;background:var(--loss)"></b></div>')


def table_page(key, season, frame, table, projection, generated):
    name = COMPETITIONS[key]['name']
    league = frame[frame['round'] <= um.LEAGUE_PHASE_ROUNDS]
    played = int(league['hg'].notna().sum())
    total = len(league)
    knockout_played = int(frame[frame['round'] > um.LEAGUE_PHASE_ROUNDS]['hg'].notna().sum())
    merged = table.merge(projection, on='team', how='left')
    rows = []
    for rank, r in enumerate(merged.itertuples(), start=1):
        zone = 'ucl' if rank <= 8 else 'drop' if rank > 24 else ''
        rows.append(
            f'<tr class="{zone}"><td class="rank">{rank}</td><td class="team">{html.escape(r.team)}</td>'
            f'<td>{r.played}</td><td>{r.points}</td><td>{r.goal_diff:+d}</td>'
            f'<td class="group">{r.expected_points:.1f}</td><td>{r.points_p10:.0f}-{r.points_p90:.0f}</td>'
            f'<td class="group">{_pct(r.top8)}</td><td>{_pct(r.playoff)}</td><td>{_pct(r.eliminated)}</td>'
            f'<td class="group">{_pct(r.round16)}</td><td>{_pct(r.quarter)}</td><td>{_pct(r.semi)}</td>'
            f'<td>{_pct(r.final)}</td><td>{_pct(r.winner)}</td></tr>')
    if played < total:
        status = f"{played} of {total} league phase matches played. The rest, and the knockout rounds, are simulated {N_SIMULATIONS:,} times."
    else:
        status = (f"League phase complete; {knockout_played} knockout matches played. "
                  f"The remaining ties are simulated {N_SIMULATIONS:,} times.")
    favourite = merged.sort_values('winner', ascending=False).iloc[0]
    body = (f'<h1>{name} {season_label(season)}</h1><p class="sub">{status} Updated {generated}.</p>'
            f'<div class="cards"><div class="card"><div class="label">Favourite</div><div class="value">{html.escape(favourite.team)}</div>'
            f'<div class="muted">{_pct(favourite.winner)} to win</div></div></div>'
            f'<div class="scroll sticky"><table><thead><tr><th></th><th class="team">Club</th><th>P</th><th>Pts</th><th>GD</th>'
            f'<th class="group">Exp. pts</th><th>Range</th><th class="group">Top 8</th><th>9-24</th><th>Out</th>'
            f'<th class="group">Last 16</th><th>QF</th><th>SF</th><th>Final</th><th>Win</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="legend">Rows are in current league phase order. Top 8 go straight to the last 16, 9th to 24th play a '
            f'two-legged knockout play-off, 25th to 36th are out. Expected points and the 10th to 90th percentile range are for '
            f'the end of the league phase. Ties on points are broken by UEFA’s order: goal difference, goals, away goals, wins, '
            f'away wins, then opponents’ points, goal difference and goals; discipline and club coefficient are replaced by lots.</p>')
    description = f"{name} {season_label(season)} projection: top eight, knockout play-off and winning chances for every club."
    return page_shell(key, f'EPLcast - {name} projections', description, body, 'index.html')


def matches_page(key, season, games, live):
    name = COMPETITIONS[key]['name']
    if len(games):
        rows = []
        for g in games.itertuples():
            stage = um.STAGES.get(int(g.round))
            label = STAGE_NAMES[stage] if stage else f'Matchday {int(g.round)}'
            rows.append(f'<tr><td class="team">{kickoff_text(g.kickoff_utc)}</td><td class="team">{html.escape(g.home)} v '
                        f'{html.escape(g.away)}<div class="stake">{label}</div>{probability_bar(g.p_home, g.p_draw, g.p_away)}</td>'
                        f'<td>{g.p_home * 100:.0f}%</td><td>{g.p_draw * 100:.0f}%</td><td>{g.p_away * 100:.0f}%</td></tr>')
        table = (f'<div class="scroll fixtures"><table><thead><tr><th class="team">Kick-off ({TIME_LABEL})</th><th class="team">Match</th>'
                 f'<th>Home</th><th>Draw</th><th>Away</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
                 f'<p class="legend">Bars show home win, draw and away win after 90 minutes. No free source of bookmaker odds '
                 f'covers UEFA matches, so these are the model’s figures only.</p>')
    else:
        table = '<p class="muted">No upcoming fixtures are published yet.</p>'
    body = (f'<h1>Next matches</h1><p class="sub">{name} {season_label(season)}: match probabilities from the model.</p>{table}'
            f'{live_section(live)}'
            f'<p class="legend">Every prediction is saved before kick-off in '
            f'<a href="https://github.com/hle0110/EPLcast/blob/main/predictions/{key}/match_predictions.csv">match_predictions.csv</a>.</p>')
    return page_shell(key, f'EPLcast - {name} match predictions', f'{name} match predictions for the next matchday.', body, 'matches.html')


def method_page(key, scores, params):
    name = COMPETITIONS[key]['name']
    own = scores[scores['competition'] == key]
    seasons = f"{season_label(int(scores['season'].min()))} to {season_label(int(scores['season'].max()))}"
    body = f"""<div class="prose"><h1>How the {name} projection works</h1>
<p class="sub">Ratings for clubs across Europe, a goal model, and {N_SIMULATIONS:,} simulations of the rest of the competition.</p>
<h2>Ratings</h2>
<p>Every club gets an Elo-style rating from its domestic league results (21 European leagues from football-data.co.uk) and its
European results: the Champions League since 2017-18, the Europa League since 2019-20 and the Conference League since 2024-25. A club’s strength is its rating within its
league plus a level for the league itself. Domestic matches move only the club rating. European matches move the club rating and
also the level of both leagues, which is how leagues are compared. Clubs from leagues without data are rated from their European
matches only, starting below the covered leagues.</p>
<h2>Matches</h2>
<p>The rating gap sets the expected goals for each side through a Poisson model fitted on earlier European matches, with a home
edge that is zero at neutral venues. Win, draw and loss probabilities follow from the goal distributions.</p>
<h2>Simulation</h2>
<p>Each simulation plays the remaining league phase matches, ranks the 36 clubs by UEFA’s rules, then draws and plays the
knockout bracket: 9th to 24th in two-legged play-offs (9/10 v 23/24, 11/12 v 21/22, 13/14 v 19/20, 15/16 v 17/18), the winners against
the top eight in the last 16 on UEFA’s fixed bracket, then quarter-finals, semi-finals and a final at a neutral venue. Level ties go to
extra time, then penalties as a coin flip. Ties already drawn by UEFA are used as published. Ratings are not updated inside a simulation.</p>
<h2>How good is it</h2>
<p>On {len(scores):,} European matches from {seasons}, each predicted by a goal model fitted only on earlier seasons, the model picked the
right result {scores['hit'].mean() * 100:.1f}% of the time with log loss {scores['loss'].mean():.3f}. For the {name} alone:
{own['hit'].mean() * 100:.1f}% and {own['loss'].mean():.3f} over {len(own):,} matches. Always picking the home side would be right
{scores['home'].mean() * 100:.1f}% of the time. There is no bookmaker comparison, because no free source of UEFA odds was found.</p>
<h2>What it cannot see</h2>
<ul><li>Injuries, squad rotation, transfers and managerial changes.</li><li>Clubs from leagues without data are rated on few matches.</li>
<li>Fixture congestion and the importance of each game to each club.</li></ul></div>"""
    return page_shell(key, f'EPLcast - {name} method', f'How the EPLcast {name} projection is made and how accurate it is.', body,
                      'methodology.html')


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as handle:
        handle.write(text)


def with_predictions(games, rates, params):
    if not len(games):
        return games
    diff = [rates.strength[h] - rates.strength[a] for h, a in zip(games['home'], games['away'])]
    neutral = [um.STAGES.get(int(r)) == 'final' for r in games['round']]
    probs = um.outcome_probabilities(params, diff, neutral)
    home_rate, away_rate = um.goal_rates(params, diff, neutral)
    return games.assign(p_away=probs[:, 0], p_draw=probs[:, 1], p_home=probs[:, 2], home_rate=home_rate, away_rate=away_rate)


def build(key, domestic, matches, ratings, history, params, scores, now, generated):
    season, frame = choose_season(matches, key, now.tz_localize(None))
    if season is None:
        raise RuntimeError(f"no usable {key} season")
    stale = stale_results(frame, now)
    if stale > MAX_STALE:
        raise RuntimeError(f"{key}: {stale} matches played more than {STALE_DAYS} days ago have no result in the feed")
    league = frame[frame['round'] <= um.LEAGUE_PHASE_ROUNDS]
    teams = sorted(set(league['home']) | set(league['away']))
    missing = [t for t in teams if um.rating_name(t) not in ratings]
    if missing:
        print(f"::warning::{key}: no rating history for {', '.join(missing)}, rated at the base level")
    table = um.league_phase_table(league, teams)
    if len(table) < len(teams):
        table = pd.concat([table, pd.DataFrame([{'team': t, 'played': 0, 'points': 0, 'goal_diff': 0, 'goals_for': 0}
                                                for t in teams if t not in set(table['team'])])], ignore_index=True)
    projection = um.simulate_competition(frame, ratings, params, N_SIMULATIONS)
    rates = um.Rates(ratings, params, teams)
    games = with_predictions(upcoming(frame, now), rates, params)
    folder = os.path.join('docs', COMPETITIONS[key]['folder'])
    soon = with_predictions(upcoming(frame, now, HORIZON_DAYS), rates, params)
    write_live_data(os.path.join(folder, 'api', 'live.json'),
                    [live_match(g.kick, g.home, g.away, (g.p_away, g.p_draw, g.p_home), (g.home_rate, g.away_rate))
                     for g in soon.itertuples()], now, generated)
    write(os.path.join(folder, 'index.html'), table_page(key, season, frame, table, projection, generated))
    write(os.path.join(folder, 'methodology.html'), method_page(key, scores, params))
    teams_json = []
    for r in table.merge(projection, on='team').itertuples():
        teams_json.append({'team': r.team, 'played': r.played, 'points': r.points, 'goal_diff': r.goal_diff,
                           'expected_points': r.expected_points, 'points_p10': r.points_p10, 'points_p90': r.points_p90,
                           **{k: getattr(r, k) for k in um.OUTCOMES}, 'position_probabilities': r.position_probabilities})
    write(os.path.join(folder, 'api', 'projection.json'), json.dumps(_clean(
        {'competition': COMPETITIONS[key]['name'], 'season': season_label(season), 'generated': generated,
         'simulations': N_SIMULATIONS, 'teams': teams_json}), indent=1))
    write(os.path.join(folder, 'api', 'fixtures.json'), json.dumps(_clean({'generated': generated, 'fixtures': [
        {'kickoff_utc': pd.Timestamp(g.kickoff_utc).strftime('%Y-%m-%dT%H:%MZ'), 'round': int(g.round), 'home': g.home,
         'away': g.away, 'home_win': g.p_home, 'draw': g.p_draw, 'away_win': g.p_away} for g in games.itertuples()]}), indent=1))
    today = now.strftime('%Y-%m-%d')
    rows = [{'predicted_on': today, 'season': season, 'round': int(g.round), 'kickoff_utc': g.kickoff_utc,
             'home_team_name': g.home, 'away_team_name': g.away, 'p_home': round(float(g.p_home), 4),
             'p_draw': round(float(g.p_draw), 4), 'p_away': round(float(g.p_away), 4)} for g in games.itertuples()]
    log = update_log(rows, os.path.join('predictions', key, 'match_predictions.csv'), today)
    live = live_record(log, frame, season)
    write(os.path.join(folder, 'matches.html'), matches_page(key, season, games, live))
    projection.drop(columns='position_probabilities').to_csv(os.path.join('predictions', key, 'projection.csv'), index=False)
    print(f"{COMPETITIONS[key]['name']} {season_label(season)}: {int(league['hg'].notna().sum())} league phase matches played, "
          f"{len(rows)} predictions logged, favourite {projection.sort_values('winner').iloc[-1]['team']}")


def learn_spellings(domestic, matches, season):
    clubs = set(domestic['home']) | set(domestic['away'])
    recent = matches[matches['season'] >= season - 1]
    names = {n for n in set(recent['home']) | set(recent['away']) if n not in um.UEFA_NAMES and n not in clubs}
    used = {um.rating_name(n) for n in set(recent['home']) | set(recent['away'])}
    matched = match_names(names, clubs - used, min_score=SAFE_SPELLING_SCORE)
    for name, club in sorted(matched.items()):
        print(f"  UEFA name {name} read as {club}")
    um.UEFA_NAMES.update(matched)


def main():
    now = pd.Timestamp.now(tz='UTC')
    generated = now.strftime('%-d %b %Y, %H:%M UTC')
    domestic = pd.read_csv(DOMESTIC_PATH)
    matches = pd.read_csv(MATCHES_PATH, keep_default_na=False, na_values=[''])
    learn_spellings(domestic, matches, current_season())
    ratings, history = um.compute_ratings(domestic, matches)
    params = um.fit_goal_model(history)
    scores = held_out_scores(history)
    for key in COMPETITIONS:
        build(key, domestic, matches, ratings, history, params, scores, now, generated)


if __name__ == '__main__':
    main()
