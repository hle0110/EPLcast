import datetime
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import load_data, engineer_features, FEATURE_COLUMNS, TOP_DIVISION
from models import BlendedMatchModel, DrawCalibratedModel, adjust_draws, fit_draw_factor
from simulate import (run_simulations, summarize_simulations, predict_fixtures, predict_goals, finishing_positions,
                      table_from_results, head_to_head_from_results, OUTCOME_ORDER, TABLE_KEYS,
                      LADDERS)
from schedule import load_schedule, announced_clubs, SCHEDULE_PATH
from market import fetch_market
from update_data import current_season_year
from insights import (position_probabilities, points_ranges, upcoming_fixtures, fixtures_to_log, remaining_for_team, match_stakes,
                      update_prediction_log, score_prediction_log, score_probabilities, bookmaker_probabilities,
                      calibration_bins, elo_history, recent_results, outcome_codes, live_match_records,
                      cumulative_track_record, simulated_fixture_probabilities, club_scenarios, log_loss_gap,
                      PREDICTION_LOG_PATH)
from site_builder import write_site
from live_page import HORIZON_DAYS, live_match, write_live_data
from leagues import LEAGUE, LEAGUES, league_path

DATA_PATH = league_path("data", LEAGUE, "matches.csv")
PRED_TABLE_PATH = league_path("predictions", LEAGUE, "epl_season_projection.csv" if not LEAGUE['folder'] else "season_projection.csv")
HISTORY_PATH = league_path("predictions", LEAGUE, "probability_history.csv")
DOCS_DIR = league_path("docs", LEAGUE)
POSITION_PATH = league_path("predictions", LEAGUE, "position_probabilities.csv")
N_FUTURE_SEASONS = 1
N_SIMULATIONS = 5000
MODEL_C = 0.8
TEAMS_PER_SEASON = LEAGUE['teams']
FIRST_TRAINING_SEASON = 2018
FIRST_HELD_OUT_SEASON = 2022
SIMULATION_ELO_SIGMA = 0.0
DRAW_INDEX = OUTCOME_ORDER.index('draw')

def training_rows(df):
    return df[df['season'] >= FIRST_TRAINING_SEASON]

def fit_match_model(train):
    return BlendedMatchModel(C=MODEL_C).fit(train[FEATURE_COLUMNS], train['result'], train['home_team_score'], train['away_team_score'])

OTHER_LEAGUE_CACHE = {}

def other_league_matches(key):
    if key not in OTHER_LEAGUE_CACHE:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), league_path("data", LEAGUES[key], "matches.csv"))
        OTHER_LEAGUE_CACHE[key], _ = engineer_features(load_data(path))
    return OTHER_LEAGUE_CACHE[key]

def model_data(df, league=LEAGUE):
    if not league['pooled']:
        return df
    others = [other_league_matches(key) for key in LEAGUES if key != league['key']]
    return pd.concat([df] + others, ignore_index=True)

def training_before(df, cutoff, league=LEAGUE):
    pool = model_data(df, league)
    return training_rows(pool[pool['match_date'] < cutoff])

def rolling_origin_folds(top_flight):
    folds = []
    for season in sorted(s for s in top_flight['season'].unique() if s > FIRST_HELD_OUT_SEASON):
        season_matches = top_flight[top_flight['season'] == season]
        if len(season_matches) < 20:
            continue
        folds.append((f"{season}-{str(season + 1)[-2:]}", season_matches['match_date'].min(), season_matches.index))
    return folds

def season_probabilities(df, top_flight, season):
    test = top_flight[top_flight['season'] == season]
    train = training_before(df, test['match_date'].min())
    model = fit_match_model(train)
    classes = list(model.classes_)
    return model.predict_proba(test[FEATURE_COLUMNS])[:, [classes.index(o) for o in OUTCOME_ORDER]], test


def held_out_probabilities(df, top_flight):
    seasons = sorted(s for s in top_flight['season'].unique() if s >= FIRST_HELD_OUT_SEASON)
    return {int(s): season_probabilities(df, top_flight, s) for s in seasons}


def draw_factor_before(held_out, season):
    earlier = [s for s in sorted(held_out) if s < season]
    if not earlier:
        return 1.0
    proba = np.vstack([held_out[s][0] for s in earlier])
    codes = np.concatenate([outcome_codes(held_out[s][1]['result']) for s in earlier])
    return fit_draw_factor(proba, codes, DRAW_INDEX)


def evaluate_model(df, top_flight, held_out=None):
    folds = rolling_origin_folds(top_flight)
    if not folds:
        print("Not enough seasons for a held-out evaluation, skipping it")
        return None

    seasons = []
    pooled_probs = []
    pooled_results = []
    print(f"\nRolling-origin evaluation ({len(folds)} held-out seasons, each trained only on matches before it started)")
    held_out = held_out if held_out is not None else held_out_probabilities(df, top_flight)
    for name, cutoff_date, test_index in folds:
        test = top_flight.loc[test_index]
        season = int(test['season'].iloc[0])
        draw_factor = draw_factor_before(held_out, season)
        proba = adjust_draws(held_out[season][0], DRAW_INDEX, draw_factor)
        accuracy, loss = score_probabilities(proba, test['result'])
        row = {'season': name, 'matches': len(test), 'baseline': float((test['result'] == 'home team win').mean()),
               'accuracy': accuracy, 'log_loss': loss, 'book_accuracy': None, 'book_log_loss': None,
               'draw_factor': draw_factor}
        if test[['odds_home', 'odds_draw', 'odds_away']].notna().all().all():
            row['book_accuracy'], row['book_log_loss'] = score_probabilities(bookmaker_probabilities(test), test['result'])
        seasons.append(row)
        pooled_probs.append(proba)
        pooled_results.append(test['result'])
        book = f"  bookmakers {row['book_accuracy']:.3f}" if row['book_accuracy'] is not None else ""
        print(f"  {name:8s} n={len(test):3d}  home-win baseline {row['baseline']:.3f}  model {accuracy:.3f}  log loss {loss:.3f}"
              f"  draw factor {draw_factor:.2f}{book}")

    n = sum(r['matches'] for r in seasons)
    totals = {key: sum(r[key] * r['matches'] for r in seasons) / n for key in ['baseline', 'accuracy', 'log_loss']}
    print(f"\n  Weighted over {n:,} held-out matches")
    print(f"    Always-predict-home-win baseline : accuracy {totals['baseline']:.4f}")
    print(f"    Model                            : accuracy {totals['accuracy']:.4f}  log loss {totals['log_loss']:.4f}")
    summary = {'accuracy': totals['accuracy'], 'log_loss': totals['log_loss'], 'baseline': totals['baseline'],
               'matches': n, 'seasons': seasons, 'book_accuracy': None, 'book_log_loss': None}
    priced = [r for r in seasons if r['book_accuracy'] is not None]
    if len(priced) == len(seasons):
        summary['book_accuracy'] = sum(r['book_accuracy'] * r['matches'] for r in seasons) / n
        summary['book_log_loss'] = sum(r['book_log_loss'] * r['matches'] for r in seasons) / n
        print(f"    Bookmakers' closing odds         : accuracy {summary['book_accuracy']:.4f}  log loss {summary['book_log_loss']:.4f}")
    print()
    summary['calibration'] = calibration_bins(np.vstack(pooled_probs), pd.concat(pooled_results))
    return summary

def infer_season_clubs(df, top_flight, current_season):
    season_matches = top_flight[top_flight['season'] == current_season]
    appeared = set(season_matches['home_team_name']) | set(season_matches['away_team_name'])
    lower_divisions = df[(df['season'] == current_season) & (df['tier'] > 1)]
    playing_below = set(lower_divisions['home_team_name']) | set(lower_divisions['away_team_name'])
    previous = df[df['season'] == current_season - 1]
    stayed_up = set(previous[previous['tier'] == 1]['home_team_name']) | set(previous[previous['tier'] == 1]['away_team_name'])
    came_up = set(previous[previous['tier'] == 2]['home_team_name']) | set(previous[previous['tier'] == 2]['away_team_name'])
    inferred = appeared | ((stayed_up | came_up) - playing_below)
    return appeared, inferred, stayed_up

def resolve_current_teams(df, top_flight, current_season):
    season_matches = top_flight[top_flight['season'] == current_season]
    appeared, inferred, stayed_up = infer_season_clubs(df, top_flight, current_season)
    if len(appeared) == TEAMS_PER_SEASON:
        return sorted(appeared), season_matches, True

    if len(inferred) == TEAMS_PER_SEASON:
        print(f"  only {len(appeared)} clubs have played so far, "
              f"inferred the full {TEAMS_PER_SEASON} from this season's lower divisions")
        return sorted(inferred), season_matches, True

    print(f"  cannot identify {TEAMS_PER_SEASON} clubs for this season yet "
          f"({len(appeared)} have played, {len(inferred)} inferred)")
    return sorted(stayed_up), season_matches, False


def actual_table(season_matches, teams, head_to_head=LEAGUE['head_to_head']):
    rows = []
    for team in teams:
        home = season_matches[season_matches['home_team_name'] == team]
        away = season_matches[season_matches['away_team_name'] == team]
        wins = int((home['home_team_score'] > home['away_team_score']).sum() + (away['away_team_score'] > away['home_team_score']).sum())
        draws = int((home['home_team_score'] == home['away_team_score']).sum() + (away['away_team_score'] == away['home_team_score']).sum())
        losses = int((home['home_team_score'] < home['away_team_score']).sum() + (away['away_team_score'] < away['home_team_score']).sum())
        goals_for = int(home['home_team_score'].sum() + away['away_team_score'].sum())
        goals_against = int(home['away_team_score'].sum() + away['home_team_score'].sum())
        rows.append({
            'Team': team,
            'Played': wins + draws + losses,
            'Points': wins * 3 + draws,
            'GoalDiff': goals_for - goals_against,
        })
    table = pd.DataFrame(rows).sort_values(['Points', 'GoalDiff'], ascending=False).reset_index(drop=True)
    if head_to_head:
        names = list(teams)
        played = table_from_results(season_matches, names)
        mutual = head_to_head_from_results(season_matches, names)
        arrays = {key: np.array([[played[team][key] for team in names]]) for key in TABLE_KEYS}
        arrays.update({key: mutual[key][None, :, :] for key in mutual})
        if head_to_head in LADDERS:
            arrays['Ladder'] = head_to_head
        if head_to_head == 'spain':
            arrays['Restart'] = True
        place = dict(zip(names, finishing_positions(arrays)[0]))
        table = table.assign(order=table['Team'].map(place)).sort_values('order').drop(columns='order').reset_index(drop=True)
    table['Position'] = table.index + 1
    return table


def recent_form(season_matches, history, teams, window=5):
    form = {}
    pool = history
    for team in teams:
        played = pool[(pool['home_team_name'] == team) | (pool['away_team_name'] == team)]
        played = played.sort_values('match_date', kind='mergesort').tail(window)
        marks = []
        for row in played.itertuples():
            if row.home_team_name == team:
                scored, conceded = row.home_team_score, row.away_team_score
            else:
                scored, conceded = row.away_team_score, row.home_team_score
            marks.append('W' if scored > conceded else ('D' if scored == conceded else 'L'))
        form[team] = marks
    return form


def record_history(projection, season, matches_played, path=HISTORY_PATH):
    today = datetime.date.today().isoformat()
    columns = ['Team', 'Rank', 'Points', 'TitleProb', 'Top4Prob', 'RelegationProb']
    columns += ['PlayoffProb'] if 'PlayoffProb' in projection.columns else []
    snapshot = projection[projection['Season'] == season][columns].copy()
    snapshot.insert(0, 'recorded_on', today)
    snapshot.insert(1, 'season', season)
    snapshot.insert(2, 'matches_played', matches_played)
    if os.path.exists(path):
        existing = pd.read_csv(path)
        prior = existing[existing['season'] == season]
        if len(prior):
            latest = prior[prior['recorded_on'] == prior['recorded_on'].max()]
            same_progress = int(latest['matches_played'].iloc[0]) == matches_played
            previous_odds = latest.set_index('Team')['TitleProb'].round(4)
            current_odds = snapshot.set_index('Team')['TitleProb'].round(4)
            same_odds = previous_odds.reindex(current_odds.index).equals(current_odds)
            if same_progress and same_odds:
                return existing
        existing = existing[~((existing['recorded_on'] == today) & (existing['season'] == season))]
        snapshot = pd.concat([existing, snapshot], ignore_index=True)
    snapshot.to_csv(path, index=False)
    return snapshot


def club_details(df, results, season, teams, schedule, season_matches, model, elo_ratings):
    table = results['tables'][season]
    ranges = points_ranges(table, teams).set_index('Team')
    positions = position_probabilities(table, teams).set_index('Team')
    remaining = {}
    if season_matches is not None and schedule is not None:
        remaining = {team: remaining_for_team(schedule, season_matches, team) for team in teams}
    pairs = sorted({(home, away) for fixtures in remaining.values() for _, home, away in fixtures})
    simulated = simulated_fixture_probabilities(results) if remaining else {}
    missing = [pair for pair in pairs if pair not in simulated]
    fixture_probs = dict(simulated)
    fixture_probs.update({pair: p for pair, p in zip(missing, predict_fixtures(model, df, elo_ratings, season, teams, missing))})
    simulated_positions = finishing_positions(table) if remaining and results['fixtures'] else None
    current = table_from_results(season_matches, teams) if simulated_positions is not None else {}
    details = {}
    for team in teams:
        scenarios = (club_scenarios(results, season, team, simulated_positions, current[team]['Points'])
                     if simulated_positions is not None else [])
        details[team] = {
            'scenarios': scenarios,
            'range': ranges.loc[team].to_dict(),
            'positions': positions.loc[team].values.tolist(),
            'elo': elo_history(df, team, season - 1),
            'recent': recent_results(df, team, 6),
            'remaining': [(kickoff, home, away, fixture_probs[(home, away)]) for kickoff, home, away in remaining.get(team, [])],
        }
    return details


def main():
    print(f"Starting {LEAGUE['name']} Predictor")

    if not os.path.exists(DATA_PATH):
        print(f"ERROR: data file not found at {DATA_PATH}")
        print("Run 'python update_data.py --rebuild' to download the dataset first")
        return

    df = load_data(DATA_PATH)
    print(f"Loaded {len(df):,} matches from {DATA_PATH} ({df['match_date'].min().date()} to {df['match_date'].max().date()})")

    df, elo_ratings = engineer_features(df)
    top_flight = df[df['division'] == TOP_DIVISION]
    print(f"{len(top_flight):,} {TOP_DIVISION} matches, {len(df):,} matches in total across {len(LEAGUE['divisions'])} divisions")

    held_out = held_out_probabilities(df, top_flight)
    metrics = evaluate_model(df, top_flight, held_out)

    train = training_rows(model_data(df))
    print(f"Training final model on {len(train):,} matches{' from all five leagues' if LEAGUE['pooled'] else ''} "
          f"from {FIRST_TRAINING_SEASON}-{str(FIRST_TRAINING_SEASON + 1)[-2:]} onward, "
          f"earlier seasons only warm up the ratings")
    base_model = fit_match_model(train)
    current_season = int(top_flight['season'].max())
    announced = announced_clubs(df, current_season_year()) if current_season_year() > current_season else None
    if announced:
        current_season = current_season_year()
    final_model = DrawCalibratedModel(base_model, draw_factor_before(held_out, current_season))
    print(f"Draw calibration factor {final_model.draw_factor:.2f}, fitted on held-out seasons before {current_season}")

    season_label = f"{current_season}-{str(current_season + 1)[-2:]}"
    current_teams, season_matches, teams_known = resolve_current_teams(df, top_flight, current_season)
    announced = announced_clubs(df, current_season)
    if announced and (not teams_known or not len(season_matches)):
        current_teams, teams_known = announced, True
    played = len(season_matches)
    total_fixtures = TEAMS_PER_SEASON * (TEAMS_PER_SEASON - 1)
    project_current = teams_known
    complete = teams_known and played >= total_fixtures
    schedule = load_schedule(current_season, current_teams) if project_current else None

    if complete:
        print(f"\n{season_label} is complete, showing the final table until the next fixture list is published")
    elif project_current:
        print(f"\n{season_label} is in progress: {played} of {total_fixtures} matches played")
        print(f"Simulating the remaining {total_fixtures - played} fixtures {N_SIMULATIONS:,} times, "
              f"then {N_FUTURE_SEASONS} further seasons")
        print("  using the published fixture order" if schedule is not None else "  fixture list unavailable, using a random fixture order")
    else:
        print(f"\n{season_label} has only just started, projecting full seasons with last season's clubs")

    results = run_simulations(
        final_model, df, current_season, current_teams, elo_ratings,
        n_future_seasons=N_FUTURE_SEASONS, n_simulations=N_SIMULATIONS,
        project_current=project_current, schedule=schedule, elo_sigma=SIMULATION_ELO_SIGMA,
    )
    projection = summarize_simulations(results, current_teams)

    os.makedirs(os.path.dirname(PRED_TABLE_PATH), exist_ok=True)
    projection.to_csv(PRED_TABLE_PATH, index=False)

    headline_season = current_season if project_current else current_season + 1
    headline = projection[projection['Season'] == headline_season]
    label = f"{headline_season}-{str(headline_season + 1)[-2:]}"
    print(f"\nProjected final {label} table (average of {N_SIMULATIONS:,} simulations)")
    shown = ['Rank', 'Team', 'Points', 'Wins', 'Draws', 'Losses', 'GoalDiff', 'TitleProb', 'Top4Prob', 'RelegationProb']
    display = headline[shown + (['PlayoffProb'] if 'PlayoffProb' in headline.columns else [])]
    print(display.to_string(index=False))

    position_table = position_probabilities(results['tables'][headline_season], current_teams)
    position_table.insert(0, 'Season', headline_season)
    position_table.to_csv(POSITION_PATH, index=False)

    upcoming = []
    logged = 0
    prediction_log = None
    if project_current:
        status_line = f"{played} of {total_fixtures} matches played. Remaining fixtures simulated {N_SIMULATIONS:,} times."
        if complete:
            status_line = (f"Season complete. This is the final table. Projections for {current_season + 1}-{str(current_season + 2)[-2:]} "
                           f"start when its fixture list is published.")
        elif not played:
            status_line = f"The season has not started. Every fixture simulated {N_SIMULATIONS:,} times."
        standings = actual_table(season_matches, current_teams)
        form = recent_form(season_matches, df, current_teams)
        history_rows = record_history(projection, headline_season, played)
        now = pd.Timestamp.now(tz='UTC')
        upcoming = upcoming_fixtures(schedule, season_matches, now)
        pairs = [(home, away) for _, home, away, _ in upcoming]
        probabilities = predict_fixtures(final_model, df, elo_ratings, current_season, current_teams, pairs)
        goals = predict_goals(final_model, df, elo_ratings, current_season, current_teams, pairs)
        stakes = match_stakes(results, current_season, pairs)
        market = fetch_market()
        upcoming = [{'kickoff': kickoff, 'home': home, 'away': away, 'round': rnd, 'p': p, 'stakes': stake,
                     'market': market.get((home, away)), 'goals': (float(goal[0]), float(goal[1]))}
                    for (kickoff, home, away, rnd), p, stake, goal in zip(upcoming, probabilities, stakes, goals)]
        to_log = fixtures_to_log(schedule, season_matches, now)
        log_probabilities = predict_fixtures(final_model, df, elo_ratings, current_season, current_teams,
                                             [(home, away) for _, home, away, _ in to_log])
        log_rows = [{'predicted_on': datetime.date.today().isoformat(), 'season': current_season,
                     'kickoff_utc': kickoff.strftime('%Y-%m-%d %H:%M'), 'home_team_name': home,
                     'away_team_name': away, 'p_home': round(float(p[2]), 4),
                     'p_draw': round(float(p[1]), 4), 'p_away': round(float(p[0]), 4),
                     **dict(zip(['m_away', 'm_draw', 'm_home'],
                                [round(v, 4) for v in market.get((home, away), (np.nan,) * 3)]))}
                    for (kickoff, home, away, _), p in zip(to_log, log_probabilities)]
        logged = len(log_rows)
        soon = fixtures_to_log(schedule, season_matches, now, HORIZON_DAYS)
        soon_pairs = [(home, away) for _, home, away, _ in soon]
        soon_probabilities = predict_fixtures(final_model, df, elo_ratings, current_season, current_teams, soon_pairs)
        soon_goals = predict_goals(final_model, df, elo_ratings, current_season, current_teams, soon_pairs)
        write_live_data(os.path.join(DOCS_DIR, 'api', 'live.json'),
                        [live_match(kickoff, home, away, p, goal)
                         for (kickoff, home, away, _), p, goal in zip(soon, soon_probabilities, soon_goals)],
                        now, datetime.date.today().isoformat())
        prediction_log = update_prediction_log(log_rows, datetime.date.today().isoformat(), PREDICTION_LOG_PATH)
    else:
        status_line = (f"{season_label} has only just begun and its line-up is not confirmed in the data yet, "
                       f"so this shows the season after.")
        standings = None
        form = None
        history_rows = None
    if prediction_log is None and os.path.exists(PREDICTION_LOG_PATH):
        prediction_log = pd.read_csv(PREDICTION_LOG_PATH)

    live_records = live_match_records(prediction_log, df, pd.read_csv(SCHEDULE_PATH) if os.path.exists(SCHEDULE_PATH) else None)
    clubs = club_details(df, results, headline_season, current_teams, schedule,
                         season_matches if project_current else None, final_model, elo_ratings)
    accuracy_text = f"{metrics['accuracy'] * 100:.1f}%" if metrics else "n/a"
    meta = {
        'status_line': status_line,
        'played': played if project_current else 0,
        'total': total_fixtures,
        'simulations': N_SIMULATIONS,
        'accuracy': accuracy_text,
        'last_match_date': top_flight['match_date'].max(),
        'standings': standings,
        'form': form,
        'history': history_rows,
        'positions': position_table,
        'upcoming': upcoming,
        'clubs': clubs,
        'metrics': metrics,
        'live_score': score_prediction_log(prediction_log, df),
        'live_records': live_records,
        'live_cumulative': cumulative_track_record(live_records),
        'live_gap': log_loss_gap(live_records),
        'generated': datetime.date.today().isoformat(),
        'complete': complete,
    }
    write_site(projection, headline_season, meta, DOCS_DIR)

    print(f"\nSaved projected standings to {PRED_TABLE_PATH}")
    print(f"Saved finishing position probabilities to {POSITION_PATH}")
    if history_rows is not None:
        print(f"Saved probability history to {HISTORY_PATH}")
    if logged:
        print(f"Logged {logged} upcoming match predictions to {PREDICTION_LOG_PATH}")
    print(f"Saved the site to {DOCS_DIR}/")
    print("All done")

if __name__ == "__main__":
    main()
