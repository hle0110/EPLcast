import json
import os
import sys
import time
import urllib.request
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from team_name_map import canonical_name
from club_names import match_names
from leagues import LEAGUE, league_path

SCHEDULE_PATH = league_path("data", LEAGUE, "fixtures.csv")
RESULTS_PATH = league_path("data", LEAGUE, "matches.csv")
SCHEDULE_URL = "https://fixturedownload.com/feed/json/" + LEAGUE['feed'] + "-{season}"
FETCH_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 10
TEAMS_PER_SEASON = LEAGUE['teams']
SCHEDULE_ALIASES = LEAGUE['aliases']
SCHEDULE_COLUMNS = ['season', 'round', 'kickoff_utc', 'home_team_name', 'away_team_name']


def schedule_name(name):
    name = str(name).strip()
    return SCHEDULE_ALIASES.get(name, canonical_name(name))


def parse_schedule(entries, season):
    rows = []
    for entry in entries:
        rows.append({
            'season': season,
            'round': int(entry['RoundNumber']),
            'kickoff_utc': pd.to_datetime(entry['DateUtc'], utc=True).strftime('%Y-%m-%d %H:%M'),
            'home_team_name': schedule_name(entry['HomeTeam']),
            'away_team_name': schedule_name(entry['AwayTeam']),
        })
    frame = pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)
    return frame.sort_values(['kickoff_utc', 'home_team_name'], kind='mergesort').reset_index(drop=True)


def eligible_clubs(matches, season):
    previous = matches[(matches['season'] == season - 1) & (matches['tier'] <= 2)]
    current = matches[matches['season'] == season]
    below = current[current['tier'] > 1]
    top = current[current['tier'] == 1]
    clubs = set(previous['home_team_name']) | set(previous['away_team_name'])
    clubs -= set(below['home_team_name']) | set(below['away_team_name'])
    return clubs | set(top['home_team_name']) | set(top['away_team_name'])


def match_new_spellings(frame, season, path=RESULTS_PATH):
    if not os.path.exists(path):
        return frame
    clubs = eligible_clubs(pd.read_csv(path, usecols=['season', 'tier', 'home_team_name', 'away_team_name']), season)
    listed = set(frame['home_team_name']) | set(frame['away_team_name'])
    matched = match_names(listed - clubs, clubs - listed)
    for name, club in sorted(matched.items()):
        print(f"  fixture feed name {name} read as {club}")
    return frame.replace({'home_team_name': matched, 'away_team_name': matched}) if matched else frame


def schedule_problems(frame, size=TEAMS_PER_SEASON):
    problems = []
    teams = set(frame['home_team_name']) | set(frame['away_team_name'])
    expected = size * (size - 1)
    if len(teams) != size:
        problems.append(f"{len(teams)} clubs instead of {size}")
    if len(frame) != expected:
        problems.append(f"{len(frame)} fixtures instead of {expected}")
    if frame.duplicated(subset=['home_team_name', 'away_team_name']).any():
        problems.append("duplicate fixtures")
    if (frame['home_team_name'] == frame['away_team_name']).any():
        problems.append("a club playing itself")
    return problems


def repair_reversed_legs(frame):
    frame = frame.copy()
    pairs = list(zip(frame['home_team_name'], frame['away_team_name']))
    for home, away in sorted(set(pairs)):
        rows = [i for i, pair in zip(frame.index, pairs) if pair == (home, away)]
        if len(rows) != 2 or (away, home) in pairs:
            continue
        later = frame.loc[rows, 'kickoff_utc'].astype(str).idxmax()
        frame.loc[later, ['home_team_name', 'away_team_name']] = [away, home]
        print(f"::warning::fixture feed lists {home} v {away} twice and never the return, "
              f"treating the later one as {away} v {home}")
    return frame


def fetch_schedule(season):
    url = SCHEDULE_URL.format(season=season)
    last_error = None
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'EPLcast'})
            with urllib.request.urlopen(request, timeout=30) as response:
                return parse_schedule(json.loads(response.read().decode('utf-8')), season)
        except Exception as exc:
            last_error = exc
        if attempt < FETCH_ATTEMPTS:
            time.sleep(RETRY_DELAY_SECONDS)
    print(f"  fixture list unreachable after {FETCH_ATTEMPTS} attempts ({last_error})")
    return None


def update_schedule(season, path=SCHEDULE_PATH):
    fresh = fetch_schedule(season)
    if fresh is None:
        print("::warning::fixture list download failed, using the last saved copy")
        return False
    fresh = repair_reversed_legs(match_new_spellings(fresh, season))
    problems = schedule_problems(fresh)
    if problems:
        print(f"::warning::fixture list rejected ({', '.join(problems)}), using the last saved copy")
        return False
    if os.path.exists(path):
        existing = pd.read_csv(path)
        others = existing[existing['season'] != season]
        fresh = pd.concat([others, fresh], ignore_index=True)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fresh.to_csv(path, index=False)
    print(f"  fixture list saved to {path}")
    return True


def load_schedule(season, teams, path=SCHEDULE_PATH):
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path)
    frame = frame[frame['season'] == season].reset_index(drop=True)
    if len(frame) == 0 or schedule_problems(frame):
        return None
    if set(frame['home_team_name']) | set(frame['away_team_name']) != set(teams):
        return None
    frame['kickoff_utc'] = pd.to_datetime(frame['kickoff_utc'], utc=True)
    return frame


def announced_clubs(matches, season, path=SCHEDULE_PATH):
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path)
    frame = frame[frame['season'] == season]
    if len(frame) == 0 or schedule_problems(frame):
        return None
    clubs = set(frame['home_team_name']) | set(frame['away_team_name'])
    return sorted(clubs) if clubs <= eligible_clubs(matches, season) else None
