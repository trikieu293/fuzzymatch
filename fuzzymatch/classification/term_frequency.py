"""Term-frequency adjustments for match posteriors (v1.3 Phase A).

Fellegi-Sunter treats agreement levels as exchangeable across values, but a
collision on a rare value ("zz-q4-9911") is stronger evidence than a collision
on a ubiquitous one ("rent expense"). Following Splink's term-frequency
customization, we correct match posteriors in log-odds space using corpus
value frequencies: rare right-side values add bits, common values add ~none.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

_EPS = 1e-9

# Minimum per-field similarity for a field to contribute a TF bonus.
# Chosen by ER-Magellan A/B sweep (experiments/tf_bar_sweep.py): 0.9
# dominates lower bars on every dataset without triggering the correlated-
# field regressions seen at 0.7.
TF_AGREEMENT_BAR = 0.9


def value_frequencies(values: Iterable[object]) -> dict[str, float]:
    """Normalized-value frequency shares over one column's corpus.

    Values are casefolded/whitespace-stripped; shares sum to ~1.0.
    """
    counts: Counter[str] = Counter(str(v).strip().casefold() for v in values if v is not None)
    total = sum(counts.values())
    if total == 0:
        return {}
    return {value: count / total for value, count in counts.items()}


def baseline_collision_freq(freqs: Mapping[str, float]) -> float:
    """Expected random collision probability u_bar = sum(f^2) for a column."""
    if not freqs:
        return 1.0
    return sum(f * f for f in freqs.values())


def logit2(p: float) -> float:
    p = min(max(p, _EPS), 1.0 - _EPS)
    return float(np_log2(p / (1.0 - p)))


def sigmoid2(x: float) -> float:
    return float(1.0 / (1.0 + 2.0 ** (-x)))


def tf_bonus(
    freq: float,
    max_bits: float = 3.0,
    *,
    baseline_freq: float | None = None,
) -> float:
    """Evidence adjustment (bits) for agreeing on a value of corpus frequency ``freq``.

    When ``baseline_freq`` is omitted (backward-compatible legacy mode), returns
    a non-negative bonus in ``[0, max_bits]``. When ``baseline_freq`` is given
    (e.g. ``baseline_collision_freq(freqs)``), returns a signed Winkler/Splink
    log2-odds shift ``log2(baseline_freq / freq)`` clamped to
    ``[-max_bits, max_bits]``: rare values gain bits, ubiquitous values lose
    bits, and uniform collisions shift by ``0.0``.
    """
    if baseline_freq is None:
        return min(max_bits, max(0.0, float(np_log2(1.0 / (max(freq, 0.0) + _EPS)))))
    raw = float(np_log2((max(baseline_freq, 0.0) + _EPS) / (max(freq, 0.0) + _EPS)))
    return max(-max_bits, min(max_bits, raw))


def np_log2(x: float) -> float:
    from math import log2

    return log2(max(x, _EPS))
