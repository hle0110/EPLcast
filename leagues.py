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
        'direct_relegation': 3,
        'playoff': False,
        'names': {},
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
        'head_to_head': 'italy',
        'direct_relegation': 3,
        'playoff': False,
        'names': {},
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
    'laliga': {
        'key': 'laliga',
        'name': 'La Liga',
        'divisions': {
            'SP1': ('La Liga', 1),
            'SP2': ('Segunda División', 2),
        },
        'folder': 'laliga',
        'feed': 'la-liga',
        'teams': 20,
        'aliases': {
            'Athletic Club': 'Athletic Club',
            'Atlético de Madrid': 'Atlético Madrid',
            'CA Osasuna': 'Osasuna',
            'Celta': 'Celta Vigo',
            'Deportivo Alavés': 'Alavés',
            'Elche CF': 'Elche',
            'FC Barcelona': 'Barcelona',
            'Getafe CF': 'Getafe',
            'Levante UD': 'Levante',
            'Málaga CF': 'Málaga',
            'R. Racing Club': 'Racing Santander',
            'RC Deportivo': 'Deportivo La Coruña',
            'RCD Espanyol de Barcelona': 'Espanyol',
            'Rayo Vallecano': 'Rayo Vallecano',
            'Real Betis': 'Real Betis',
            'Real Sociedad': 'Real Sociedad',
            'Sevilla FC': 'Sevilla',
            'Valencia CF': 'Valencia',
            'Villarreal CF': 'Villarreal',
        },
        'direct_relegation': 3,
        'playoff': False,
        'names': {
            'Alaves': 'Alavés',
            'Alcorcon': 'Alcorcón',
            'Almeria': 'Almería',
            'Ath Bilbao': 'Athletic Club',
            'Ath Madrid': 'Atlético Madrid',
            'Betis': 'Real Betis',
            'Cadiz': 'Cádiz',
            'Castellon': 'Castellón',
            'Celta': 'Celta Vigo',
            'Cordoba': 'Córdoba',
            'Espanol': 'Espanyol',
            'La Coruna': 'Deportivo La Coruña',
            'Leganes': 'Leganés',
            'Leonesa': 'Cultural Leonesa',
            'Logrones': 'Logroñés',
            'Malaga': 'Málaga',
            'Mirandes': 'Mirandés',
            'Oviedo': 'Real Oviedo',
            'Santander': 'Racing Santander',
            'Sociedad': 'Real Sociedad',
            'Sociedad B': 'Real Sociedad B',
            'Sp Gijon': 'Sporting Gijón',
            'Vallecano': 'Rayo Vallecano',
            'Valladolid': 'Real Valladolid',
            'Zaragoza': 'Real Zaragoza',
        },
        'timezone': 'Europe/Madrid',
        'time_label': 'Spanish time',
        'head_to_head': 'spain',
        'title_prefix': 'EPLcast La Liga',
        'heading_prefix': 'La Liga ',
        'data_note': ('top two Spanish divisions', 'Seasons from 2017-18 to 2020-21 only warm up the ratings; '
                      'the model learns from 2021-22 onward.'),
        'promoted_note': ' The model settings were tuned on English football\nand have not been tuned separately for Spain.',
        'ties_note': 'Ties are broken by the meetings between the level clubs first.',
        'rules_note': ('Two clubs level on points are separated by goal difference in their meetings, then overall goal '
                       'difference and goals scored. Three or more are separated by points and then goal difference in the '
                       'meetings between them, then overall goal difference and goals scored, starting again for any clubs '
                       'still level. Meetings count once all of them have been played. Fair play points and a neutral-ground '
                       'play-off, the final steps, are replaced by lots.'),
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
