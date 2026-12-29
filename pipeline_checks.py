import datetime
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from schedule import SCHEDULE_PATH, TEAMS_PER_SEASON, schedule_problems
from update_data import DATA_PATH, current_season_year
from main import infer_season_clubs
from leagues import LEAGUE

TOP_DIVISION = LEAGUE['name']
FULL_SEASON = TEAMS_PER_SEASON * (TEAMS_PER_SEASON - 1)
MAX_RESULT_AGE_DAYS = 9
SOURCE_LAG_DAYS = 2
MIN_UNREPORTED_FIXTURES = 3
XG_WINDOW = 20
MAX_MISSING_XG = 5
STATUS_OK = 0
STATUS_BLOCKED = 1
STATUS_DEGRADED = 3


def season_label(season):
    return f"{season}-{str(season + 1)[-2:]}"


def result_count_problems(matches, season):
    top = matches[(matches['division'] == TOP_DIVISION) & (matches['season'] == season)]
    played = set(top['home_team_name']) | set(top['away_team_name'])
    problems = []
    if len(played) > TEAMS_PER_SEASON:
        problems.append(f"{len(played)} clubs have {season_label(season)} results instead of at most {TEAMS_PER_SEASON}")
    if len(top) > FULL_SEASON:
        problems.append(f"{len(top)} {season_label(season)} results instead of at most {FULL_SEASON}")
    return problems


def awaiting_season(fixtures, matches, season):
    started = ((matches['division'] == TOP_DIVISION) & (matches['season'] == season)).any()
    listed = fixtures is not None and (fixtures['season'] == season).any()
    return not started and not listed


def fixture_list_problems(fixtures, matches, season):
    if fixtures is None or len(fixtures) == 0:
        return ["the fixture list is missing or empty"]
    current = fixtures[fixtures['season'] == season]
    if len(current) == 0:
        return [f"the fixture list has no {season_label(season)} fixtures, it is stale"]
    problems = [f"{season_label(season)} fixture list: {problem}" for problem in schedule_problems(current)]
    top = matches[(matches['division'] == TOP_DIVISION) & (matches['season'] == season)]
    played = set(top['home_team_name']) | set(top['away_team_name'])
    problems += result_count_problems(matches, season)
    listed = set(current['home_team_name']) | set(current['away_team_name'])
    unknown = sorted(played - listed)
    if unknown:
        problems.append(f"clubs with results but missing from the fixture list: {', '.join(unknown)}")
    expected = expected_clubs(matches, season)
    if expected is not None and expected != listed:
        missing = sorted(expected - listed)
        extra = sorted(listed - expected)
        problems.append(f"{season_label(season)} fixture list clubs do not match the clubs in the results data "
                        f"(expected but missing: {', '.join(missing) or 'none'}; "
                        f"listed but not expected: {', '.join(extra) or 'none'}); add the spelling to SCHEDULE_ALIASES")
    return problems


def expected_clubs(matches, season):
    top = matches[matches['division'] == TOP_DIVISION]
    appeared, inferred, _ = infer_season_clubs(matches, top, season)
    for clubs in (appeared, inferred):
        if len(clubs) == TEAMS_PER_SEASON:
            return clubs
    return None


def stale_results_problem(matches, fixtures, now):
    top = matches[matches['division'] == TOP_DIVISION]
    if len(top) == 0:
        return f"no {TOP_DIVISION} results on file"
    newest = pd.to_datetime(top['match_date']).max().normalize()
    today = now.normalize()
    age = (today - newest).days
    if age <= MAX_RESULT_AGE_DAYS or fixtures is None or len(fixtures) == 0:
        return None
    kickoffs = pd.to_datetime(fixtures['kickoff_utc'], utc=True).dt.tz_localize(None)
    due = kickoffs[(kickoffs.dt.normalize() > newest) & (kickoffs <= now - datetime.timedelta(days=SOURCE_LAG_DAYS))]
    if len(due) < MIN_UNREPORTED_FIXTURES:
        return None
    return (f"the newest {TOP_DIVISION} result is {newest.date()}, {age} days old, "
            f"but {len(due)} fixtures kicked off after it; the results source looks stale")


def missing_xg_warning(matches, season):
    recent = matches[(matches['division'] == TOP_DIVISION) & (matches['season'] == season)]
    recent = recent.sort_values('match_date', kind='mergesort').tail(XG_WINDOW)
    missing = int(recent['home_xg'].isna().sum()) if 'home_xg' in recent else len(recent)
    if missing <= MAX_MISSING_XG:
        return None
    return (f"{missing} of the last {len(recent)} {TOP_DIVISION} results have no expected goals; "
            f"ratings use an estimate from shots for them")


def check_files(data_path=DATA_PATH, schedule_path=SCHEDULE_PATH, now=None):
    now = now or pd.Timestamp.now(tz='UTC').tz_localize(None)
    season = current_season_year(now.date())
    matches = pd.read_csv(data_path, low_memory=False)
    fixtures = pd.read_csv(schedule_path) if os.path.exists(schedule_path) else None
    warning = missing_xg_warning(matches, season)
    if warning:
        print(f"::warning::{warning}")
    blocking = result_count_problems(matches, season)
    stale = stale_results_problem(matches, fixtures, now)
    if stale:
        blocking.append(stale)
    if awaiting_season(fixtures, matches, season):
        print(f"{season_label(season)} has not started and its fixture list is not published yet")
        return blocking, []
    return blocking, [p for p in fixture_list_problems(fixtures, matches, season) if p not in blocking]


def run_checks(data_path=DATA_PATH, schedule_path=SCHEDULE_PATH, now=None):
    blocking, degraded = check_files(data_path, schedule_path, now)
    return degraded + blocking


def main():
    blocking, degraded = check_files()
    for problem in blocking + degraded:
        print(f"::error::{problem}")
    if blocking:
        print(f"Data health check failed with {len(blocking) + len(degraded)} problem(s)")
        return STATUS_BLOCKED
    if degraded:
        print("The fixture list cannot be used, so the season is simulated in a random order and no matches are predicted")
        return STATUS_DEGRADED
    print("Data health check passed")
    return STATUS_OK


if __name__ == "__main__":
    sys.exit(main())
