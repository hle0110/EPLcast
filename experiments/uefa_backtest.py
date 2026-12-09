import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import uefa_model as um
from uefa_data import DOMESTIC_PATH, MATCHES_PATH

TEST_SEASONS = [2022, 2023, 2024, 2025, 2026]


def match_scores(history, seasons=TEST_SEASONS):
    rows = []
    for season in seasons:
        train = history[history['season'] < season]
        test = history[history['season'] == season]
        params = um.fit_goal_model(train)
        probs = um.outcome_probabilities(params, test['diff'], test['neutral'])
        outcome = np.where(test['hg'] > test['ag'], 2, np.where(test['hg'] == test['ag'], 1, 0))
        rows.append(pd.DataFrame({'season': season, 'competition': test['competition'].values,
                                  'loss': -np.log(probs[np.arange(len(test)), outcome]),
                                  'hit': probs.argmax(1) == outcome, 'home': outcome == 2}))
    return pd.concat(rows, ignore_index=True)


def projection_scores(domestic, matches, seasons=(2024, 2025), checkpoints=(0, 4, 6), n_sims=2000):
    rows = []
    for competition in ('champions-league', 'europa-league'):
        for season in seasons:
            full = matches[(matches['competition'] == competition) & (matches['season'] == season)]
            league = full[full['round'] <= um.LEAGUE_PHASE_ROUNDS]
            teams = sorted(set(league['home']) | set(league['away']))
            final = um.league_phase_table(league, teams)
            rank = {team: i + 1 for i, team in enumerate(final['team'])}
            reached = {team: set() for team in teams}
            for row in full[full['round'] > um.LEAGUE_PHASE_ROUNDS].itertuples():
                stage = um.STAGES[int(row.round)]
                for team in (row.home, row.away):
                    reached[team].add(stage)
            last = full[full['round'] == full['round'].max()].iloc[0]
            champion = last.home if last.hg > last.ag else last.away if last.ag > last.hg else None
            for checkpoint in checkpoints:
                cutoff = league[league['round'] > checkpoint]['kickoff_utc'].min()
                ratings, history = um.compute_ratings(domestic, matches, until=cutoff)
                params = um.fit_goal_model(history)
                hidden = full.copy()
                hidden.loc[hidden['kickoff_utc'] >= cutoff, ['hg', 'ag']] = np.nan
                hidden = hidden[(hidden['round'] <= um.LEAGUE_PHASE_ROUNDS)]
                for label, rated in (('model', ratings), ('equal', {})):
                    result = um.simulate_competition(hidden, rated, params if label == 'model' else (params[0], params[1], 0.0), n_sims)
                    for r in result.itertuples():
                        actual = {'top8': rank[r.team] <= 8, 'top24': rank[r.team] <= 24,
                                  'quarter': 'quarter' in reached[r.team], 'winner': r.team == champion}
                        rows.append({'competition': competition, 'season': season, 'checkpoint': checkpoint, 'model': label,
                                     'top8': (r.top8 - actual['top8']) ** 2,
                                     'top24': (1 - r.eliminated - actual['top24']) ** 2,
                                     'quarter': (r.quarter - actual['quarter']) ** 2,
                                     'winner': (r.winner - actual['winner']) ** 2})
    return pd.DataFrame(rows)


def main():
    domestic = pd.read_csv(DOMESTIC_PATH)
    matches = pd.read_csv(MATCHES_PATH)
    _, history = um.compute_ratings(domestic, matches)
    scores = match_scores(history)
    print(scores.groupby('season')[['loss', 'hit']].mean().round(4))
    print(scores.groupby('competition')[['loss', 'hit']].mean().round(4))
    print(f"all {len(scores)} matches: log loss {scores['loss'].mean():.4f}, correct {scores['hit'].mean() * 100:.1f}%, "
          f"home win share {scores['home'].mean() * 100:.1f}%")
    projections = projection_scores(domestic, matches)
    print(projections.groupby(['checkpoint', 'model'])[['top8', 'top24', 'quarter', 'winner']].mean().round(4))


if __name__ == '__main__':
    main()
