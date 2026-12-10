import os
import sys
from math import lgamma
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feature_ideas as fi
from models import ScaledLogisticModel
from simulate import OUTCOME_ORDER
from main import MODEL_C, training_rows

MAX_GOALS = 10
CODES = {'away team win': 0, 'draw': 1, 'home team win': 2}


def ordinal_fit(x, y, alpha=1.0):
    k = x.shape[1]

    def loss(theta):
        beta, c1, gap = theta[:k], theta[k], np.exp(theta[k + 1])
        z = x @ beta
        p_away = 1 / (1 + np.exp(-(c1 - z)))
        p_not_home = 1 / (1 + np.exp(-(c1 + gap - z)))
        probs = np.c_[p_away, p_not_home - p_away, 1 - p_not_home]
        return -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).sum() + alpha * (beta ** 2).sum() / 2

    return minimize(loss, np.r_[np.zeros(k), -0.5, 0.0], method='L-BFGS-B').x


def ordinal_predict(theta, x):
    k = x.shape[1]
    z = x @ theta[:k]
    p_away = 1 / (1 + np.exp(-(theta[k] - z)))
    p_not_home = 1 / (1 + np.exp(-(theta[k] + np.exp(theta[k + 1]) - z)))
    return np.c_[p_away, p_not_home - p_away, 1 - p_not_home]


def poisson_outcomes(lh, la):
    goals = np.arange(MAX_GOALS + 1)
    lf = np.array([lgamma(g + 1.0) for g in goals])
    ph = np.exp(goals[None] * np.log(lh[:, None]) - lh[:, None] - lf[None])
    pa = np.exp(goals[None] * np.log(la[:, None]) - la[:, None] - lf[None])
    joint = ph[:, :, None] * pa[:, None, :]
    lower = np.tril(np.ones((MAX_GOALS + 1, MAX_GOALS + 1)), -1)
    home = (joint * lower[None]).sum((1, 2))
    away = (joint * lower.T[None]).sum((1, 2))
    draw = joint.sum((1, 2)) - home - away
    p = np.c_[away, draw, home]
    return p / p.sum(1, keepdims=True)


class FormStudy(fi.Study):
    def raw(self, form, key, season):
        cache_key = (form, key, season)
        if cache_key in self.cache:
            return self.cache[cache_key]
        test = self.season(key, season)
        cutoff = test['match_date'].min()
        train = training_rows(self.pool[self.pool['match_date'] < cutoff])
        columns = fi.BASE
        if form == 'logistic':
            model = ScaledLogisticModel(C=MODEL_C).fit(train[columns], train['result'])
            classes = list(model.classes_)
            p = model.predict_proba(test[columns])[:, [classes.index(o) for o in OUTCOME_ORDER]]
        elif form == 'ordinal':
            scaler = StandardScaler().fit(train[columns])
            y = train['result'].map(CODES).to_numpy()
            theta = ordinal_fit(scaler.transform(train[columns]), y)
            q = ordinal_predict(theta, scaler.transform(test[columns]))
            p = np.zeros_like(q)
            for name, idx in CODES.items():
                p[:, OUTCOME_ORDER.index(name)] = q[:, idx]
        elif form == 'poisson':
            scaler = StandardScaler().fit(train[columns])
            xs, xt = scaler.transform(train[columns]), scaler.transform(test[columns])
            home = PoissonRegressor(alpha=1e-3, max_iter=500).fit(xs, train['home_team_score'])
            away = PoissonRegressor(alpha=1e-3, max_iter=500).fit(xs, train['away_team_score'])
            q = poisson_outcomes(home.predict(xt), away.predict(xt))
            p = np.zeros_like(q)
            for name, idx in CODES.items():
                p[:, OUTCOME_ORDER.index(name)] = q[:, idx]
        else:
            parts = form.split('+')
            p = np.mean([self.raw(part, key, season) for part in parts], axis=0)
        self.cache[cache_key] = p
        return p

    def evaluate(self, form):
        return super().evaluate(form)


def main():
    study = FormStudy()
    assert set(OUTCOME_ORDER) == set(CODES)
    reference = study.evaluate('logistic')
    rng = np.random.default_rng(5)
    print(f"logistic: log loss {reference['loss'].mean():.4f}, accuracy {reference['hit'].mean() * 100:.2f}% over {len(reference):,}")
    for form in ('ordinal', 'poisson', 'logistic+poisson', 'logistic+ordinal+poisson'):
        r = study.evaluate(form)
        difference = r['loss'].values - reference['loss'].values
        means = np.array([difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(4000)])
        seasons = (r[r['season'] < 2026].groupby(['league', 'season'])['loss'].mean()
                   - reference[reference['season'] < 2026].groupby(['league', 'season'])['loss'].mean())
        print(f"{form:26s} {difference.mean():+.4f} 95% [{np.percentile(means, 2.5):+.4f}, {np.percentile(means, 97.5):+.4f}] "
              f"worst season {seasons.max():+.4f} accuracy {r['hit'].mean() * 100:.2f}%")
        print('   accuracy ' + ', '.join(f'{k} {v * 100:+.1f}' for k, v in
                                        (r.groupby('league')['hit'].mean() - reference.groupby('league')['hit'].mean()).items()))


if __name__ == '__main__':
    main()
