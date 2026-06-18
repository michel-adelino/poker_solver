"""Pure, nicegui-free off-path CELL RENDERING helpers (color / marker / opacity).

The SHOW-RESIDUAL off-path policy (``poker_solver.postflop_offpath`` /
``poker_solver.preflop_offpath``) classifies each cell as on-path (``None``), a
SUPPRESS reason (``folded`` / ``all_in`` / ``blocked`` — the combo is OUT OF
HAND), or a SHOW-RESIDUAL low-confidence reason (``deviation_low_conf`` /
``cross_street_low_conf`` — the residual is KEPT but DIMMED). This module turns a
reason code into the *visual language* — a background color, a stable CSS
marker, and an opacity — so the PREFLOP chart and the POSTFLOP range matrix render
the two terminal situations (folded vs all-in) and the dimmed residuals
identically.

Source of truth for the scheme: ``ui/views/preflop_chart.py``
(``off_path_cell_rgb`` / ``off_path_cell_css`` / ``off_path_cell_marker`` +
``_OFF_PATH_FADE`` + the 0.45 low-confidence opacity). The constants here are
kept byte-for-byte identical to that module so the two views look the same; this
module exists so the range matrix can reuse the scheme WITHOUT importing the
(heavier, eventually-nicegui-bound) chart module, and without any circular-import
risk. It has NO nicegui / AppState coupling — pure functions over a reason code.

The reason codes mirror ``poker_solver.postflop_offpath`` exactly:
  * ``"folded"`` / ``"all_in"`` / ``"blocked"`` -> SUPPRESS (out of hand).
  * ``"deviation_low_conf"`` / ``"cross_street_low_conf"`` -> SHOW-RESIDUAL,
    dimmed.
  * ``None`` -> on-path (render normally).
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Reason codes (mirror poker_solver.postflop_offpath — kept local so this pure
# module has no import dependency on the engine package).
# --------------------------------------------------------------------------- #
REASON_FOLDED = "folded"
REASON_ALL_IN = "all_in"
REASON_BLOCKED = "blocked"
REASON_DEVIATION_LOW_CONF = "deviation_low_conf"
REASON_CROSS_STREET_LOW_CONF = "cross_street_low_conf"

# The SUPPRESS reasons — the combo is OUT OF HAND (no decision here).
_SUPPRESS_REASONS = frozenset(
    {REASON_FOLDED, REASON_ALL_IN, REASON_BLOCKED}
)
# The SHOW-RESIDUAL reasons — the residual is KEPT but DIMMED (low confidence).
_LOW_CONF_REASONS = frozenset(
    {REASON_DEVIATION_LOW_CONF, REASON_CROSS_STREET_LOW_CONF}
)

# --------------------------------------------------------------------------- #
# Color anchors — IDENTICAL to ui/views/preflop_chart.py (the source of truth).
# --------------------------------------------------------------------------- #
# Folded -> fold-grey; all-in -> jam-dark-red. These two are deliberately
# OPPOSITE hues so the two terminal situations are never conflated.
_COLOR_FOLD: tuple[int, int, int] = (100, 100, 100)
_COLOR_JAM: tuple[int, int, int] = (140, 20, 20)
_COLOR_EMPTY: tuple[int, int, int] = (28, 28, 28)

# How far a SUPPRESSED off-path cell's prior-action anchor is pulled toward the
# empty/neutral background. Matches ``preflop_chart._OFF_PATH_FADE``.
_OFF_PATH_FADE: float = 0.45

# Opacity applied to a SHOWN-but-DIMMED low-confidence residual cell (the cell
# keeps its real strategy color; only the opacity de-emphasizes it). Matches the
# ``opacity = "0.45"`` branch in ``preflop_chart._render_cell``.
LOW_CONF_OPACITY: str = "0.45"


def is_suppress_reason(reason: str | None) -> bool:
    """``True`` when ``reason`` means the combo is OUT OF HAND (suppress)."""
    return reason in _SUPPRESS_REASONS


def is_low_confidence_reason(reason: str | None) -> bool:
    """``True`` when ``reason`` means SHOW the residual but DIM it."""
    return reason in _LOW_CONF_REASONS


def off_path_cell_rgb(reason: str | None) -> tuple[int, int, int]:
    """Background RGB for a SUPPRESSED (out-of-hand) off-path cell.

    Tinted by the combo's PRIOR (should've-been) action so the two terminal
    situations read as VISUALLY OPPOSITE at a glance — exactly as the preflop
    chart does:

      * :data:`REASON_ALL_IN` -> :data:`_COLOR_JAM` (dark-red) — already all-in.
      * :data:`REASON_FOLDED` / :data:`REASON_BLOCKED` / unknown -> fold-grey.

    The anchor is blended toward :data:`_COLOR_EMPTY` by ``1 - _OFF_PATH_FADE``
    so the cell is faded (signals "off-path") yet keeps the prior-action hue.
    """
    anchor = _COLOR_JAM if reason == REASON_ALL_IN else _COLOR_FOLD
    p = _OFF_PATH_FADE
    r = int(round(anchor[0] * p + _COLOR_EMPTY[0] * (1.0 - p)))
    g = int(round(anchor[1] * p + _COLOR_EMPTY[1] * (1.0 - p)))
    b = int(round(anchor[2] * p + _COLOR_EMPTY[2] * (1.0 - p)))
    return (r, g, b)


def off_path_cell_css(reason: str | None) -> str:
    """CSS ``rgb(...)`` background for a SUPPRESSED off-path cell.

    Folded / blocked cells read grey, already-all-in cells read dark-red —
    distinct hues so the two terminal situations are not conflated.
    """
    r, g, b = off_path_cell_rgb(reason)
    return f"rgb({r},{g},{b})"


def off_path_cell_marker(reason: str | None) -> str:
    """Stable per-reason CSS marker class for the RANGE-MATRIX cell.

    Distinguishes the situations for testability + styling (the
    ``range-matrix-`` namespace mirrors the chart's ``preflop-chart-`` markers):

      * :data:`REASON_ALL_IN`  -> ``"range-matrix-cell-allin"``
      * :data:`REASON_FOLDED`  -> ``"range-matrix-cell-folded"``
      * :data:`REASON_BLOCKED` -> ``"range-matrix-cell-blocked"``
      * a low-confidence reason -> ``"range-matrix-cell-lowconf"``
      * ``None`` (on-path) -> ``""`` (no extra marker)

    The folded and all-in markers are DELIBERATELY DISTINCT — the core
    consistency-with-preflop requirement (folded != all_in).
    """
    if reason == REASON_ALL_IN:
        return "range-matrix-cell-allin"
    if reason == REASON_FOLDED:
        return "range-matrix-cell-folded"
    if reason == REASON_BLOCKED:
        return "range-matrix-cell-blocked"
    if reason in _LOW_CONF_REASONS:
        return "range-matrix-cell-lowconf"
    return ""


def off_path_cell_opacity(reason: str | None) -> str:
    """CSS opacity for a cell given its off-path ``reason``.

    A SHOW-RESIDUAL low-confidence residual is dimmed (:data:`LOW_CONF_OPACITY`)
    while KEEPING its real strategy color; everything else (on-path, suppressed,
    blocked) renders at full opacity (the suppressed cell's faded background +
    em-dash already signal out-of-hand).
    """
    return LOW_CONF_OPACITY if reason in _LOW_CONF_REASONS else "1"
