import io
import os
import sys
import urllib.request
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leagues import LEAGUE
from update_data import source_name

MARKET_URL = "https://www.football-data.co.uk/fixtures.csv"
MARKET_DIVISION = next(iter(LEAGUE['divisions']))
MARKET_COLUMNS = ['AvgH', 'AvgD', 'AvgA']


def parse_market(text, division=MARKET_DIVISION):
    frame = pd.read_csv(io.StringIO(text.lstrip('﻿')))
    if not set(['Div', 'HomeTeam', 'AwayTeam'] + MARKET_COLUMNS).issubset(frame.columns):
        return {}
    frame = frame[frame['Div'] == division]
    result = {}
    for row in frame.itertuples(index=False):
        odds = np.array([getattr(row, 'AvgA'), getattr(row, 'AvgD'), getattr(row, 'AvgH')], dtype=float)
        if not np.all(np.isfinite(odds)) or np.any(odds <= 1.0):
            continue
        implied = 1.0 / odds
        pair = (source_name(str(row.HomeTeam).strip()), source_name(str(row.AwayTeam).strip()))
        result[pair] = tuple(float(v) for v in implied / implied.sum())
    return result


def fetch_market(url=MARKET_URL):
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'EPLcast'})
        with urllib.request.urlopen(request, timeout=30) as response:
            return parse_market(response.read().decode('utf-8', errors='replace'))
    except Exception as exc:
        print(f"::warning::bookmaker odds unavailable ({exc}), showing the model only")
        return {}
