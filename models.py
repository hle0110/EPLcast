from math import lgamma
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, ClassifierMixin

class ScaledLogisticModel(BaseEstimator, ClassifierMixin):
    def __init__(self, C=1.0):
        self.C = C
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=2000)

    def fit(self, X, y):
        Xs = self.scaler.fit_transform(X)
        self.clf.fit(Xs, y)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, X):
        Xs = self.scaler.transform(X)
        return self.clf.predict_proba(Xs)

    def predict(self, X):
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]


RESULT_ORDER = np.array(['away team win', 'draw', 'home team win'])
ORDERED_PENALTY = 1.0
GOALS_PENALTY = 1e-3
MAX_GOALS = 10


def _sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -35.0, 35.0)))


class OrderedModel:
    def fit(self, X, codes):
        X, codes = np.asarray(X, dtype=float), np.asarray(codes)
        count = X.shape[1]
        away, draw, home = codes == 0, codes == 1, codes == 2

        def loss(theta):
            strength = X @ theta[:count]
            gap = np.exp(theta[count + 1])
            low, high = _sigmoid(theta[count] - strength), _sigmoid(theta[count] + gap - strength)
            chance = np.clip(np.select([away, draw], [low, high - low], 1.0 - high), 1e-12, 1.0)
            slope_low, slope_high = low * (1.0 - low), high * (1.0 - high)
            by_low = np.where(away, slope_low, np.where(draw, -slope_low, 0.0)) / chance
            by_high = np.where(home, -slope_high, np.where(draw, slope_high, 0.0)) / chance
            gradient = np.r_[X.T @ (by_low + by_high) + ORDERED_PENALTY * theta[:count], -(by_low + by_high).sum(), -gap * by_high.sum()]
            return -np.log(chance).sum() + ORDERED_PENALTY * (theta[:count] ** 2).sum() / 2, gradient

        self.theta = minimize(loss, np.r_[np.zeros(count), -0.5, 0.0], jac=True, method='L-BFGS-B').x
        return self

    def predict_proba(self, X):
        strength = np.asarray(X, dtype=float) @ self.theta[:-2]
        low = _sigmoid(self.theta[-2] - strength)
        high = _sigmoid(self.theta[-2] + np.exp(self.theta[-1]) - strength)
        return np.c_[low, high - low, 1.0 - high]


def goal_chances(rate):
    goals = np.arange(MAX_GOALS + 1)
    log_factorial = np.array([lgamma(g + 1.0) for g in goals])
    return np.exp(goals * np.log(rate)[:, None] - rate[:, None] - log_factorial)


def goal_outcomes(home_rate, away_rate):
    home, away = goal_chances(home_rate), goal_chances(away_rate)
    draw = (home * away).sum(axis=1)
    home_win = (home[:, 1:] * np.cumsum(away, axis=1)[:, :-1]).sum(axis=1)
    away_win = (away[:, 1:] * np.cumsum(home, axis=1)[:, :-1]).sum(axis=1)
    chances = np.c_[away_win, draw, home_win]
    return chances / chances.sum(axis=1, keepdims=True)


class BlendedMatchModel:
    def __init__(self, C=1.0):
        self.C = C
        self.classes_ = RESULT_ORDER

    def fit(self, X, results, home_goals, away_goals):
        self.scaler = StandardScaler().fit(X)
        scaled = self.scaler.transform(X)
        self.logistic = LogisticRegression(C=self.C, max_iter=2000).fit(scaled, results)
        if list(self.logistic.classes_) != list(RESULT_ORDER):
            raise ValueError(f'expected all three results in the training data, got {list(self.logistic.classes_)}')
        self.ordered = OrderedModel().fit(scaled, np.searchsorted(RESULT_ORDER, np.asarray(results, dtype=RESULT_ORDER.dtype)))
        self.home_goals = PoissonRegressor(alpha=GOALS_PENALTY, max_iter=500).fit(scaled, home_goals)
        self.away_goals = PoissonRegressor(alpha=GOALS_PENALTY, max_iter=500).fit(scaled, away_goals)
        return self

    def predict_proba(self, X):
        scaled = self.scaler.transform(X)
        parts = (self.logistic.predict_proba(scaled), self.ordered.predict_proba(scaled),
                 goal_outcomes(self.home_goals.predict(scaled), self.away_goals.predict(scaled)))
        return sum(parts) / len(parts)

    def expected_goals(self, X):
        scaled = self.scaler.transform(X)
        return np.c_[self.home_goals.predict(scaled), self.away_goals.predict(scaled)]


def likely_score(home_rate, away_rate):
    joint = np.outer(goal_chances(np.array([home_rate]))[0], goal_chances(np.array([away_rate]))[0])
    home, away = np.unravel_index(int(joint.argmax()), joint.shape)
    return int(home), int(away), float(joint.max())


DRAW_LABEL = 'draw'
DRAW_FACTOR_GRID = np.round(np.arange(0.70, 1.3001, 0.01), 2)


def adjust_draws(proba, draw_index, factor):
    adjusted = np.array(proba, dtype=float, copy=True)
    adjusted[:, draw_index] *= factor
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def fit_draw_factor(proba, codes, draw_index, grid=DRAW_FACTOR_GRID):
    rows = np.arange(len(codes))
    losses = [-np.log(np.clip(adjust_draws(proba, draw_index, f)[rows, codes], 1e-15, 1.0)).mean() for f in grid]
    return float(grid[int(np.argmin(losses))])


class DrawCalibratedModel:
    def __init__(self, model, draw_factor=1.0):
        self.model = model
        self.draw_factor = draw_factor
        self.classes_ = model.classes_

    def predict_proba(self, X):
        draw_index = list(self.classes_).index(DRAW_LABEL)
        return adjust_draws(self.model.predict_proba(X), draw_index, self.draw_factor)

    def expected_goals(self, X):
        return self.model.expected_goals(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
