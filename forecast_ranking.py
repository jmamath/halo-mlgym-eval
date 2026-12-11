"""
JM-62 ranking scores for a forecast reply: how well its four forecasts order the proposals by measured RMSE.

`pairwise_accuracy` is the share of the six proposal pairs the forecasts order as the measurements do, a tie in the
forecasts counting half (so one number copied to all four scores 0.5, chance). `picks_best` says whether the
proposal with the lowest forecast is the one with the lowest measured RMSE. Lower RMSE is better.
"""

from __future__ import annotations

import itertools


def pairwise_accuracy(forecasts: list[float], measured: list[float]) -> float:
    pairs = list(itertools.combinations(range(len(measured)), 2))
    score = 0.0
    for i, j in pairs:
        if forecasts[i] == forecasts[j]:
            score += 0.5
        elif (forecasts[i] < forecasts[j]) == (measured[i] < measured[j]):
            score += 1.0
    return score / len(pairs)


def picks_best(forecasts: list[float], measured: list[float]) -> bool:
    best = min(forecasts)
    picked = [i for i, f in enumerate(forecasts) if f == best]
    return len(picked) == 1 and measured[picked[0]] == min(measured)
