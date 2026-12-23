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
        'pooled': False,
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
            'Chievoverona': 'Chievo',
            'Internazionale': 'Inter',
        },
        'timezone': 'Europe/Rome',
        'time_label': 'Italian time',
        'head_to_head': 'italy',
        'pooled': True,
        'direct_relegation': 3,
        'playoff': False,
        'names': {},
        'title_prefix': 'EPLcast Serie A',
        'heading_prefix': 'Serie A ',
        'data_note': ('top two Italian divisions', 'Seasons from 2017-18 to 2020-21 only warm up the ratings; '
                      'the model learns from 2021-22 onward.'),
        'promoted_note': ' The rating settings were tuned on English football\nand have not been tuned separately for Italy.',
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
        'pooled': True,
        'direct_relegation': 3,
        'playoff': False,
        'date_fixes': {('Rayo Vallecano', 'Athletic Club', '2026-10-10'): '2026-12-09'},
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
        'promoted_note': ' The rating settings were tuned on English football\nand have not been tuned separately for Spain.',
        'ties_note': 'Ties are broken by the meetings between the level clubs first.',
        'rules_note': ('Two clubs level on points are separated by goal difference in their meetings, then overall goal '
                       'difference and goals scored. Three or more are separated by points and then goal difference in the '
                       'meetings between them, then overall goal difference and goals scored, starting again for any clubs '
                       'still level. Meetings count once all of them have been played. Fair play points and a neutral-ground '
                       'play-off, the final steps, are replaced by lots.'),
    },
    'bundesliga': {
        'key': 'bundesliga',
        'name': 'Bundesliga',
        'divisions': {
            'D1': ('Bundesliga', 1),
            'D2': ('2. Bundesliga', 2),
        },
        'folder': 'bundesliga',
        'feed': 'bundesliga',
        'teams': 18,
        'aliases': {
            '1. FC Köln': 'Köln',
            '1. FC Union Berlin': 'Union Berlin',
            '1. FSV Mainz 05': 'Mainz',
            'Bayer 04 Leverkusen': 'Bayer Leverkusen',
            'Borussia Dortmund': 'Borussia Dortmund',
            'Borussia Mönchengladbach': 'Borussia Mönchengladbach',
            'Eintracht Frankfurt': 'Eintracht Frankfurt',
            'FC Augsburg': 'Augsburg',
            'FC Bayern München': 'Bayern Munich',
            'FC Schalke 04': 'Schalke 04',
            'Hamburger SV': 'Hamburg',
            'SC Paderborn 07': 'Paderborn',
            'SV Elversberg': 'Elversberg',
            'SV Werder Bremen': 'Werder Bremen',
            'Sport-Club Freiburg': 'Freiburg',
            'TSG Hoffenheim': 'Hoffenheim',
            'VfB Stuttgart': 'Stuttgart',
        },
        'pooled': True,
        'direct_relegation': 2,
        'playoff': True,
        'names': {
            'Braunschweig': 'Eintracht Braunschweig',
            'Dortmund': 'Borussia Dortmund',
            'Dresden': 'Dynamo Dresden',
            'Ein Frankfurt': 'Eintracht Frankfurt',
            'FC Koln': 'Köln',
            'Fortuna Dusseldorf': 'Fortuna Düsseldorf',
            'Greuther Furth': 'Greuther Fürth',
            'Leverkusen': 'Bayer Leverkusen',
            "M'gladbach": 'Borussia Mönchengladbach',
            'Nurnberg': 'Nürnberg',
            'Osnabruck': 'Osnabrück',
            'St Pauli': 'St. Pauli',
            'Wurzburger Kickers': 'Würzburger Kickers',
        },
        'timezone': 'Europe/Berlin',
        'time_label': 'German time',
        'head_to_head': 'germany',
        'title_prefix': 'EPLcast Bundesliga',
        'heading_prefix': 'Bundesliga ',
        'data_note': ('top two German divisions', 'Seasons from 2017-18 to 2020-21 only warm up the ratings; '
                      'the model learns from 2021-22 onward.'),
        'promoted_note': ' The rating settings were tuned on English football\nand have not been tuned separately for Germany.',
        'ties_note': 'Ties are broken by goal difference, then goals scored, then the meetings between the level clubs.',
        'rules_note': ('Clubs level on points are separated by goal difference, goals scored, the aggregate score of their '
                       'meetings, away goals in those meetings and all away goals. Meetings count once both have been played. '
                       'A final neutral-ground play-off is replaced by lots. Seventeenth and eighteenth go down; sixteenth '
                       'plays a two-leg tie against a second-division club, which is not predicted.'),
    },
    'ligue-1': {
        'key': 'ligue-1',
        'name': 'Ligue 1',
        'divisions': {
            'F1': ('Ligue 1', 1),
            'F2': ('Ligue 2', 2),
        },
        'folder': 'ligue-1',
        'feed': 'ligue-1',
        'teams': 18,
        'aliases': {
            'AJ Auxerre': 'Auxerre',
            'AS Monaco': 'Monaco',
            'Angers SCO': 'Angers',
            'ESTAC Troyes': 'Troyes',
            'Estac Troyes': 'Troyes',
            'FC Lorient': 'Lorient',
            'Havre Athletic Club': 'Le Havre',
            'LOSC': 'Lille',
            'LOSC Lille': 'Lille',
            'Le Mans FC': 'Le Mans',
            'OGC Nice': 'Nice',
            'Olympique Lyonnais': 'Lyon',
            'Olympique de Marseille': 'Marseille',
            'Paris Saint-Germain': 'Paris Saint-Germain',
            'RC Lens': 'Lens',
            'RC Strasbourg Alsace': 'Strasbourg',
            'Stade Brestois 29': 'Brest',
            'Stade Rennais FC': 'Rennes',
            'Toulouse FC': 'Toulouse',
        },
        'pooled': True,
        'direct_relegation': 2,
        'playoff': True,
        'names': {
            'Ajaccio GFCO': 'Gazélec Ajaccio',
            'Beziers': 'Béziers',
            'Bourg Peronnas': 'Bourg-Péronnas',
            'Chateauroux': 'Châteauroux',
            'Nimes': 'Nîmes',
            'Orleans': 'Orléans',
            'Paris SG': 'Paris Saint-Germain',
            'Pau FC': 'Pau',
            'Quevilly Rouen': 'Quevilly-Rouen',
            'St Etienne': 'Saint-Étienne',
        },
        'timezone': 'Europe/Paris',
        'time_label': 'French time',
        'head_to_head': 'france',
        'title_prefix': 'EPLcast Ligue 1',
        'heading_prefix': 'Ligue 1 ',
        'data_note': ('top two French divisions', 'Seasons from 2017-18 to 2020-21 only warm up the ratings; '
                      'the model learns from 2021-22 onward.'),
        'promoted_note': ' The rating settings were tuned on English football\nand have not been tuned separately for France.',
        'ties_note': 'Ties are broken by goal difference, then the meetings between the level clubs.',
        'rules_note': ('Clubs level on points are separated by goal difference, then points and goal difference in their '
                       'meetings, goals scored, wins and away wins. Meetings count once both have been played. The disciplinary '
                       'record and the draw that follow are replaced by lots. Seventeenth and eighteenth go down; sixteenth '
                       'plays a two-leg tie against a second-division club, which is not predicted. The fourth club may have to '
                       'qualify for the Champions League.'),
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
