import io
import json
import os
import sys
import time
import urllib.request
import pandas as pd

DATA_DIR = os.path.join('data', 'uefa')
DOMESTIC_PATH = os.path.join(DATA_DIR, 'domestic.csv')
MATCHES_PATH = os.path.join(DATA_DIR, 'matches.csv')
FIRST_SEASON = 2017
MAIN_DIVISIONS = ['E0', 'SC0', 'D1', 'I1', 'SP1', 'F1', 'N1', 'B1', 'P1', 'T1', 'G1']
EXTRA_COUNTRIES = ['AUT', 'DNK', 'NOR', 'POL', 'SWZ', 'SWE', 'ROU', 'RUS', 'FIN', 'IRL']
MAIN_URL = "https://www.football-data.co.uk/mmz4281/{code}/{division}.csv"
EXTRA_URL = "https://www.football-data.co.uk/new/{country}.csv"
FEED_URL = "https://fixturedownload.com/feed/json/{competition}-{season}"
COMPETITIONS = {'champions-league': 2017, 'europa-league': 2019, 'conference-league': 2024}
DOMESTIC_COLUMNS = ['date', 'league', 'home', 'away', 'hg', 'ag']
MATCH_COLUMNS = ['competition', 'season', 'round', 'kickoff_utc', 'home', 'away', 'hg', 'ag', 'location', 'winner']
DATE_FIXES = {('SP1', 'Vallecano', 'Ath Bilbao', '2026-10-10'): '2026-12-09'}
ATTEMPTS = 3
RETRY_SECONDS = 10
MAX_LOST_SOURCES = 5


def current_season(today=None):
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz='UTC').tz_localize(None)
    return today.year if today.month >= 7 else today.year - 1


def season_code(season):
    return f"{season % 100:02d}{(season + 1) % 100:02d}"


def fetch(url, missing_ok=False):
    last = None
    for attempt in range(ATTEMPTS):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'EPLcast'})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if missing_ok and exc.code == 404:
                return None
            last = exc
        except Exception as exc:
            last = exc
        if attempt < ATTEMPTS - 1:
            time.sleep(RETRY_SECONDS)
    raise RuntimeError(f"{url} unreachable ({last})")


def parse_main(raw, division):
    frame = pd.read_csv(io.BytesIO(raw), encoding='latin-1', on_bad_lines='skip')
    return _domestic_rows(frame, division)


def parse_extra(raw, country):
    frame = pd.read_csv(io.BytesIO(raw), encoding='utf-8-sig', on_bad_lines='skip')
    frame = frame.rename(columns={'Home': 'HomeTeam', 'Away': 'AwayTeam', 'HG': 'FTHG', 'AG': 'FTAG'})
    return _domestic_rows(frame, country)


def _domestic_rows(frame, league):
    needed = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
    if not set(needed).issubset(frame.columns):
        return pd.DataFrame(columns=DOMESTIC_COLUMNS)
    frame = frame.dropna(subset=needed)
    dates = pd.to_datetime(frame['Date'], format='%d/%m/%Y', errors='coerce')
    short = pd.to_datetime(frame['Date'], format='%d/%m/%y', errors='coerce')
    dates = dates.fillna(short)
    out = pd.DataFrame({'date': dates.dt.strftime('%Y-%m-%d'), 'league': league,
                        'home': frame['HomeTeam'].astype(str).str.strip(), 'away': frame['AwayTeam'].astype(str).str.strip(),
                        'hg': frame['FTHG'].astype(int), 'ag': frame['FTAG'].astype(int)})
    out = out.dropna(subset=['date'])
    out['date'] = [DATE_FIXES.get((league, h, a, d), d) for d, h, a in zip(out['date'], out['home'], out['away'])]
    return out[out['date'] >= f"{FIRST_SEASON}-07-01"]


def parse_feed(raw, competition, season):
    rows = []
    for entry in json.loads(raw.decode('utf-8')):
        rows.append({'competition': competition, 'season': season, 'round': int(entry['RoundNumber']),
                     'kickoff_utc': pd.to_datetime(entry['DateUtc'], utc=True).strftime('%Y-%m-%d %H:%M'),
                     'home': str(entry['HomeTeam']).strip(), 'away': str(entry['AwayTeam']).strip(),
                     'hg': entry['HomeTeamScore'], 'ag': entry['AwayTeamScore'], 'location': entry.get('Location') or '',
                     'winner': entry.get('Winner') or ''})
    return pd.DataFrame(rows, columns=MATCH_COLUMNS)


def domestic_frames(seasons):
    sources = [(MAIN_URL.format(code=season_code(season), division=division), parse_main, division, season == max(seasons))
               for season in seasons for division in MAIN_DIVISIONS]
    sources += [(EXTRA_URL.format(country=country), parse_extra, country, False) for country in EXTRA_COUNTRIES]
    frames, lost = [pd.DataFrame(columns=DOMESTIC_COLUMNS)], []
    for url, parse, league, missing_ok in sources:
        try:
            raw = fetch(url, missing_ok=missing_ok)
            if raw is not None:
                frames.append(parse(raw, league))
        except Exception as exc:
            lost.append(league)
            print(f"::warning::{league} results unavailable ({exc}), keeping the ones on file")
    if len(lost) > MAX_LOST_SOURCES:
        raise RuntimeError(f"{len(lost)} domestic sources failed: {', '.join(lost)}")
    return frames


def uefa_frames(seasons):
    frames = []
    for competition, first in COMPETITIONS.items():
        for season in seasons:
            if season < first:
                continue
            raw = fetch(FEED_URL.format(competition=competition, season=season), missing_ok=True)
            if raw is not None:
                frames.append(parse_feed(raw, competition, season))
    return frames


def merge(path, fresh, key, columns):
    if os.path.exists(path):
        existing = pd.read_csv(path)
        replaced = set(map(tuple, fresh[key].drop_duplicates().astype(str).values))
        keep = existing[[tuple(map(str, k)) not in replaced for k in existing[key].values]]
        fresh = pd.concat([keep, fresh], ignore_index=True)
    return fresh[columns]


def update(rebuild=False, today=None):
    season = current_season(today)
    seasons = list(range(FIRST_SEASON, season + 1)) if rebuild or not os.path.exists(DOMESTIC_PATH) else [season]
    domestic = pd.concat(domestic_frames(seasons), ignore_index=True)
    domestic['season_key'] = domestic['league'] + domestic['date'].map(lambda d: str(current_season(d)))
    old_domestic = pd.read_csv(DOMESTIC_PATH) if os.path.exists(DOMESTIC_PATH) else None
    if old_domestic is not None and not rebuild:
        old_domestic['season_key'] = old_domestic['league'] + old_domestic['date'].map(lambda d: str(current_season(d)))
        current = set(domestic['season_key'])
        before = old_domestic[old_domestic['season_key'].isin(current)].groupby('season_key').size()
        after = domestic.groupby('season_key').size()
        shrunk = [k for k, v in before.items() if after.get(k, 0) < v]
        if shrunk:
            raise RuntimeError(f"domestic source returned fewer matches than on file for {', '.join(shrunk)}")
        domestic = pd.concat([old_domestic[~old_domestic['season_key'].isin(current)], domestic], ignore_index=True)
    domestic = domestic.drop(columns='season_key').drop_duplicates().sort_values(['date', 'league', 'home'], kind='mergesort')
    frames = [frame for frame in uefa_frames(seasons) if len(frame)]
    feeds = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=MATCH_COLUMNS)
    if season not in set(feeds['season']):
        print(f"No UEFA fixture list for {season} yet, keeping the matches on file")
    matches = merge(MATCHES_PATH, feeds, ['competition', 'season'], MATCH_COLUMNS)
    matches = matches.sort_values(['kickoff_utc', 'competition', 'home'], kind='mergesort').reset_index(drop=True)
    changed = _write(DOMESTIC_PATH, domestic[DOMESTIC_COLUMNS]) | _write(MATCHES_PATH, matches)
    return changed


def _write(path, frame):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = frame.to_csv(index=False)
    if os.path.exists(path) and open(path).read() == text:
        return False
    with open(path, 'w') as handle:
        handle.write(text)
    return True


if __name__ == '__main__':
    try:
        changed = update(rebuild='--rebuild' in sys.argv)
    except Exception as exc:
        print(f"::error::UEFA data update failed: {exc}")
        sys.exit(2)
    print("UEFA data updated" if changed else "UEFA data unchanged")
    sys.exit(0 if changed else 1)
