"""Regularized Bradley-Terry ratings with draws counted as half a win."""

from __future__ import annotations

import numpy as np


RATING_MODEL_VERSION = "bradley-terry-virtual-draw-v1"
DEFAULT_PRIOR_GAMES = 1.0


def expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def fit_elo(games, anchor=None, anchor_rating: float = 0.0,
            iterations: int = 100, prior_games: float = DEFAULT_PRIOR_GAMES,
            tolerance: float = 1e-10) -> dict:
    """Fit finite, converged ratings using one virtual draw per player.

    The virtual draw against the anchor is a declared weak prior that prevents
    complete-separation divergence, such as a reference agent going 32-0.
    """
    games = list(games)
    players = sorted({g[0] for g in games} | {g[1] for g in games})
    if not players:
        return {}
    if prior_games < 0:
        raise ValueError("prior_games must be non-negative")
    reference = anchor if anchor in players else players[0]
    variables = [player for player in players if player != reference]
    index = {player: i for i, player in enumerate(variables)}
    scale = np.log(10.0) / 400.0
    skills = {player: 0.0 for player in players}
    skills[reference] = scale * (anchor_rating if anchor in players else 0.0)
    weighted_games = [(a, b, float(score), 1.0) for a, b, score in games]
    if prior_games:
        weighted_games += [(player, reference, 0.5, prior_games)
                           for player in variables]

    for _ in range(iterations):
        gradient = np.zeros(len(variables))
        information = np.zeros((len(variables), len(variables)))
        for player_a, player_b, score_a, weight in weighted_games:
            difference = skills[player_a] - skills[player_b]
            probability = 1.0 / (1.0 + np.exp(-np.clip(difference, -40.0, 40.0)))
            residual = weight * (score_a - probability)
            curvature = weight * probability * (1.0 - probability)
            ia, ib = index.get(player_a), index.get(player_b)
            if ia is not None:
                gradient[ia] += residual
                information[ia, ia] += curvature
            if ib is not None:
                gradient[ib] -= residual
                information[ib, ib] += curvature
            if ia is not None and ib is not None:
                information[ia, ib] -= curvature
                information[ib, ia] -= curvature
        if not variables:
            break
        try:
            step = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError as error:
            raise ValueError("Rating graph is disconnected; use prior_games > 0") from error
        for player, delta in zip(variables, step):
            skills[player] += float(delta)
        if float(np.max(np.abs(step))) < tolerance:
            break

    ratings = {player: skill / scale for player, skill in skills.items()}
    if anchor not in players:
        center = sum(ratings.values()) / len(ratings)
        ratings = {player: rating - center for player, rating in ratings.items()}
    return ratings
