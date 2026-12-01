import os

DEFAULT_LEAGUE = 'premier-league'
LEAGUE_VARIABLE = 'EPLCAST_LEAGUE'

LEAGUES = {
    'premier-league': {
        'key': 'premier-league',
        'name': 'Premier League',
        'divisions': {
            'E0': ('Premier League', 1),
            'E1': ('Championship', 2),
            'E2': ('League One', 3),
            'E3': ('League Two', 4),
        },
        'folder': '',
        'feed': 'epl',
        'teams': 20,
        'aliases': {
            'Man Utd': 'Manchester United',
            'Spurs': 'Tottenham Hotspur',
            'Sheffield Utd': 'Sheffield United',
        },
        'timezone': 'Europe/London',
        'time_label': 'UK time',
        'head_to_head': False,
        'title_prefix': 'EPLcast',
        'heading_prefix': '',
        'data_note': ('top four English divisions', 'Seasons from 2017-18 to 2020-21 only warm up the ratings; '
                      'the model learns from 2021-22 onward.'),
        'promoted_note': ' Promoted clubs had been overrated\nby about 0.16 points a game before that last input was added.',
        'ties_note': 'Ties go to goal difference.',
        'rules_note': '',
    },
    'serie-a': {
        'key': 'serie-a',
        'name': 'Serie A',
        'divisions': {
            'I1': ('Serie A', 1),
            'I2': ('Serie B', 2),
        },
        'folder': 'serie-a',
        'feed': 'serie-a',
        'teams': 20,
        'aliases': {
            'Internazionale': 'Inter',
        },
        'timezone': 'Europe/Rome',
        'time_label': 'Italian time',
        'head_to_head': True,
        'title_prefix': 'EPLcast Serie A',
        'heading_prefix': 'Serie A ',
        'data_note': ('top two Italian divisions', 'Seasons from 2017-18 to 2020-21 only warm up the ratings; '
                      'the model learns from 2021-22 onward.'),
        'promoted_note': ' The model settings were tuned on English football\nand have not been tuned separately for Italy.',
        'ties_note': 'Ties are broken by head-to-head record first, with a play-off for the title or for 17th place.',
        'rules_note': ('Clubs level on points are separated by head-to-head points, head-to-head goal difference, goal '
                       'difference, goals scored and then lots. A tie for first place or between 17th and 18th is settled by a '
                       'play-off, estimated here from the match model. The exception for clubs playing a European final is not '
                       'modelled.'),
    },
}


def active_league():
    key = os.environ.get(LEAGUE_VARIABLE) or DEFAULT_LEAGUE
    if key not in LEAGUES:
        raise SystemExit(f"Unknown league '{key}', expected one of {', '.join(sorted(LEAGUES))}")
    return LEAGUES[key]


def league_path(root, league, *parts):
    pieces = [root] + ([league['folder']] if league['folder'] else []) + list(parts)
    return '/'.join(pieces)


LEAGUE = active_league()
