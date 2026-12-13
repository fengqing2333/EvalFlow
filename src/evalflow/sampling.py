"""Exact risk for two fixed predictions per item under simple random sampling."""
from dataclasses import dataclass
from math import comb


@dataclass(frozen=True)
class SamplingRisk:
    full_delta: float
    p_increase: float
    p_decrease: float
    p_tie: float
    p_reverse: float | None
    mean_abs_error: float


def sampling_risk(population: int, regressions: int, improvements: int,
                  sample_size: int) -> SamplingRisk:
    """Return probabilities and accuracy differences as fractions of one."""
    N, B, C, n = population, regressions, improvements, sample_size
    if any(type(x) is not int for x in (N, B, C, n)):
        raise TypeError("Counts must be integers")
    if not 1 <= n <= N or min(B, C) < 0 or B + C > N:
        raise ValueError("Require 1 <= sample_size <= population and valid paired counts")

    neutral = N - B - C
    net = C - B
    total = comb(N, n)

    def weights(size):
        # Only counts that leave enough items in the other categories.
        return {k: comb(size, k) for k in range(max(0, n + size - N), min(n, size) + 1)}

    gains, unchanged = weights(C), weights(neutral)
    up = down = equal = error = 0
    for b, losses in weights(B).items():
        for c in range(max(0, n - b - neutral), min(C, n - b) + 1):
            count = losses * gains[c] * unchanged[n - b - c]
            if c > b:
                up += count
            elif c < b:
                down += count
            else:
                equal += count
            # Keep the common denominator n*N until the final division.
            error += count * abs((c - b) * N - net * n)

    reverse = None if net == 0 else (down if net > 0 else up) / total
    return SamplingRisk(net / N, up / total, down / total, equal / total,
                        reverse, error / (total * n * N))
