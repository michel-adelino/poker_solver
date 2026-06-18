"""Tests for the postflop off-path SHOW-RESIDUAL wiring in the range matrix.

The range matrix consumes the shipped ``poker_solver.postflop_offpath`` policy
(``mark_off_path_with_reason``) for the RvR (production true-Nash) path so deep
postflop nodes render consistently with the preflop chart:

  * a SUPPRESSED (out-of-hand) class — folded / all-in at an ancestor — is
    tinted by its PRIOR action (folded -> grey, all-in -> DARK-RED) and tagged
    ``"—"``. Folded and all-in are VISUALLY OPPOSITE (the core
    consistency-with-preflop ask), with distinct CSS markers.
  * a low-confidence residual SHOWS its real strategy DIMMED (opacity) + a
    "rarely reached" tooltip.
  * an on-path class renders normally.

These tests build SYNTHETIC ``per_history_strategy`` data (no solve) so each
reason fires deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from poker_solver.range_aggregator import (
    RangeVsRangeNashResult,
    _enumerate_combos,
    _hole_string_rust,
)
from ui import offpath_render as opr
from ui.state import RangeWithFreqs
from ui.views import range_matrix as rm


def _holes_for(hand_class: str) -> list[str]:
    """Every Rust hole-string for a hand class (the engine emits all combos)."""
    return [_hole_string_rust(c) for c in _enumerate_combos(hand_class)]


# --------------------------------------------------------------------------- #
# 1. Pure render-helper scheme (folded != all_in — the core preflop-consistency
#    requirement). No nicegui / no AppState.
# --------------------------------------------------------------------------- #


def test_folded_and_all_in_render_differently() -> None:
    """folded -> grey, all_in -> dark-red; the two terminal hues are OPPOSITE."""
    folded_rgb = opr.off_path_cell_rgb("folded")
    all_in_rgb = opr.off_path_cell_rgb("all_in")
    assert folded_rgb != all_in_rgb, "folded and all_in must be visually distinct"
    # all_in is the dark-RED family (red channel dominates); folded is grey
    # (channels roughly balanced).
    assert all_in_rgb[0] > all_in_rgb[1] and all_in_rgb[0] > all_in_rgb[2]
    assert abs(folded_rgb[0] - folded_rgb[1]) < 10  # grey: r ~= g


def test_off_path_markers_are_distinct_per_reason() -> None:
    """Each reason gets a distinct, stable CSS marker (folded != all_in)."""
    assert opr.off_path_cell_marker("folded") == "range-matrix-cell-folded"
    assert opr.off_path_cell_marker("all_in") == "range-matrix-cell-allin"
    assert opr.off_path_cell_marker("blocked") == "range-matrix-cell-blocked"
    assert (
        opr.off_path_cell_marker("deviation_low_conf")
        == "range-matrix-cell-lowconf"
    )
    assert opr.off_path_cell_marker(None) == ""
    assert (
        opr.off_path_cell_marker("folded") != opr.off_path_cell_marker("all_in")
    )


def test_low_conf_residual_is_dimmed_others_full_opacity() -> None:
    """Low-confidence residual is dimmed; on-path / suppressed are full opacity."""
    assert opr.off_path_cell_opacity("deviation_low_conf") == opr.LOW_CONF_OPACITY
    assert opr.off_path_cell_opacity("cross_street_low_conf") == opr.LOW_CONF_OPACITY
    assert float(opr.LOW_CONF_OPACITY) < 1.0
    assert opr.off_path_cell_opacity(None) == "1"
    assert opr.off_path_cell_opacity("folded") == "1"
    assert opr.off_path_cell_opacity("all_in") == "1"


def test_suppress_vs_low_conf_classification() -> None:
    assert opr.is_suppress_reason("folded")
    assert opr.is_suppress_reason("all_in")
    assert opr.is_suppress_reason("blocked")
    assert not opr.is_suppress_reason("deviation_low_conf")
    assert not opr.is_suppress_reason(None)
    assert opr.is_low_confidence_reason("deviation_low_conf")
    assert opr.is_low_confidence_reason("cross_street_low_conf")
    assert not opr.is_low_confidence_reason("folded")
    assert not opr.is_low_confidence_reason(None)


def test_render_scheme_matches_preflop_chart_source_of_truth() -> None:
    """The shared helper must produce the SAME tint as the preflop chart so the
    two views look identical (preflop_chart is the cited source of truth)."""
    from ui.views import preflop_chart as pc

    assert opr.off_path_cell_css("all_in") == pc.off_path_cell_css("all_in")
    assert opr.off_path_cell_css("folded") == pc.off_path_cell_css("folded")


# --------------------------------------------------------------------------- #
# 2. _CellRender render outputs honour the off-path fields.
# --------------------------------------------------------------------------- #


def _cell(reason: str | None, *, low_conf: bool = False) -> rm._CellRender:
    summary = rm.CellSummary(fold=0.1, call=0.2, raise_=0.7, combo_count=4)
    cell = rm._CellRender(hand_class="AA", row=0, col=0, summary=summary)
    if reason in ("folded", "all_in"):
        cell.off_path = True
        cell.off_path_reason = reason
    elif low_conf:
        cell.low_confidence = True
        cell.off_path_reason = reason
    return cell


def test_suppressed_cell_tag_is_em_dash() -> None:
    folded = _cell("folded")
    all_in = _cell("all_in")
    assert rm._cell_tag(folded.summary, folded) == "—"
    assert rm._cell_tag(all_in.summary, all_in) == "—"


def test_low_conf_cell_keeps_real_tag() -> None:
    lc = _cell("deviation_low_conf", low_conf=True)
    # The low-conf residual is NOT suppressed -> keeps its real R/C/F tag.
    assert rm._cell_tag(lc.summary, lc) == "R 70%"


def test_on_path_cell_tag_unchanged() -> None:
    onp = _cell(None)
    assert rm._cell_tag(onp.summary, onp) == "R 70%"
    # Back-compat: no cell arg -> identical to the legacy tag.
    assert rm._cell_tag(onp.summary) == "R 70%"


def test_suppressed_cell_style_uses_prior_action_tint() -> None:
    folded = _cell("folded")
    all_in = _cell("all_in")
    folded_style = rm._cell_style(folded.summary, folded)
    all_in_style = rm._cell_style(all_in.summary, all_in)
    assert opr.off_path_cell_css("folded") in folded_style
    assert opr.off_path_cell_css("all_in") in all_in_style
    assert folded_style != all_in_style  # visually opposite


def test_low_conf_cell_style_is_dimmed_but_keeps_strategy_color() -> None:
    lc = _cell("deviation_low_conf", low_conf=True)
    style = rm._cell_style(lc.summary, lc)
    assert f"opacity:{opr.LOW_CONF_OPACITY}" in style
    # The RYG strategy color is preserved (not overwritten by the off-path tint).
    assert opr.off_path_cell_css("folded") not in style
    assert opr.off_path_cell_css("all_in") not in style


def test_off_path_tooltips_are_reason_aware() -> None:
    folded = _cell("folded")
    all_in = _cell("all_in")
    lc = _cell("deviation_low_conf", low_conf=True)
    assert "folded earlier" in rm._tooltip_text("AA", folded.summary, folded)
    assert "all-in" in rm._tooltip_text("KK", all_in.summary, all_in).lower()
    lc_tip = rm._tooltip_text("QQ", lc.summary, lc)
    assert "low-confidence" in lc_tip
    assert "70% raise" in lc_tip  # the residual breakdown is still shown


# --------------------------------------------------------------------------- #
# 3. _class_off_path_reasons projection over SYNTHETIC per_history_strategy.
# --------------------------------------------------------------------------- #

_BOARD = "2h7dTc"  # flop, 3 cards (sorted)
_HISTORY = "b100r300c"  # hero bet, villain raised, hero called -> deep flop node


def _synthetic_phs() -> dict[str, list[float]]:
    """Build per_history_strategy where, at the displayed flop node ``_HISTORY``:

      * every AA combo (on-path) -> bets then calls the raise (reach ~1)
      * every KK combo (folded)  -> folds facing the raise at an ancestor

    The engine emits a row for EVERY combo of a class, so we set all 6 of each
    (mark_off_path_with_reason FAILs SAFE -> all-None if any combo's walk can't
    be computed).
    """
    phs: dict[str, list[float]] = {}

    def setkey(hole: str, hist: str, row: list[float]) -> None:
        phs[f"{hole}|{_BOARD}|f|{hist}"] = row

    for hole in _holes_for("AA"):  # on-path: idx0 bet, idx2 call the raise
        setkey(hole, "", [0.0, 1.0])
        setkey(hole, "b100r300", [0.0, 1.0, 0.0])
        setkey(hole, _HISTORY, [1.0, 0.0])
    for hole in _holes_for("KK"):  # folded: idx0 bet, idx2 FOLD (>=0.99)
        setkey(hole, "", [0.0, 1.0])
        setkey(hole, "b100r300", [1.0, 0.0, 0.0])
        setkey(hole, _HISTORY, [1.0, 0.0])
    return phs


def test_projection_marks_folded_and_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    phs = _synthetic_phs()
    result = RangeVsRangeNashResult(per_history_strategy=phs)
    range_ = RangeWithFreqs.from_string("AA, KK")
    state = SimpleNamespace()
    # Pin the displayed node's (board, history) deterministically.
    monkeypatch.setattr(rm, "_node_key_fields", lambda _s: (_BOARD, _HISTORY))
    monkeypatch.setattr(rm, "_current_tree_snapshot", lambda _s: object())

    reasons = rm._class_off_path_reasons(
        state, result, range_, board=(), matrix_player=1
    )
    assert reasons is not None
    assert reasons.get("AA") is None  # on-path -> render normally
    assert reasons.get("KK") == "folded"  # folded at an ancestor -> SUPPRESS


def test_projection_marks_all_in(monkeypatch: pytest.MonkeyPatch) -> None:
    # all-in node: hero shoved (A) at the first decision; one combo on-path.
    board = "2h7dTc"
    hist = "Ac"
    phs: dict[str, list[float]] = {}

    def setkey(hole: str, h: str, row: list[float]) -> None:
        phs[f"{hole}|{board}|f|{h}"] = row

    for hole in _holes_for("QQ"):  # idx0 token 'A' + aggressive mass 1.0 -> all_in
        setkey(hole, "", [0.0, 1.0])
        setkey(hole, hist, [1.0, 0.0])
    for hole in _holes_for("JJ"):  # idx0 token 'A' but passive -> NOT all_in
        setkey(hole, "", [1.0, 0.0])
        setkey(hole, hist, [1.0, 0.0])

    result = RangeVsRangeNashResult(per_history_strategy=phs)
    range_ = RangeWithFreqs.from_string("QQ, JJ")
    state = SimpleNamespace()
    monkeypatch.setattr(rm, "_node_key_fields", lambda _s: (board, hist))
    monkeypatch.setattr(rm, "_current_tree_snapshot", lambda _s: object())

    reasons = rm._class_off_path_reasons(
        state, result, range_, board=(), matrix_player=1
    )
    assert reasons is not None
    assert reasons.get("QQ") == "all_in"
    # all_in tint must differ from folded tint (visual-distinctness contract).
    assert opr.off_path_cell_css("all_in") != opr.off_path_cell_css("folded")


def test_projection_fail_safe_on_aggregator_only_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An aggregator-only result (no per_history_strategy) -> mark NOTHING."""
    from poker_solver.range_aggregator import RangeVsRangeResult

    result = RangeVsRangeResult(per_class_strategy={"AA": {"check": 1.0}})
    range_ = RangeWithFreqs.from_string("AA")
    state = SimpleNamespace()
    monkeypatch.setattr(rm, "_node_key_fields", lambda _s: (_BOARD, _HISTORY))
    monkeypatch.setattr(rm, "_current_tree_snapshot", lambda _s: object())
    assert (
        rm._class_off_path_reasons(state, result, range_, board=(), matrix_player=1)
        is None
    )


def test_projection_fail_safe_at_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """At the root node (empty history) nothing is off-path."""
    phs = _synthetic_phs()
    result = RangeVsRangeNashResult(per_history_strategy=phs)
    range_ = RangeWithFreqs.from_string("AA, KK")
    state = SimpleNamespace()
    monkeypatch.setattr(rm, "_node_key_fields", lambda _s: (_BOARD, ""))
    monkeypatch.setattr(rm, "_current_tree_snapshot", lambda _s: object())
    assert (
        rm._class_off_path_reasons(state, result, range_, board=(), matrix_player=1)
        is None
    )


# --------------------------------------------------------------------------- #
# 4. _build_grid_summaries_rvr threads the off-path fields onto _CellRender.
# --------------------------------------------------------------------------- #


def test_grid_builder_threads_off_path_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phs = _synthetic_phs()
    result = RangeVsRangeNashResult(
        per_history_strategy=phs,
        per_class_strategy={
            "AA": {"check": 0.2, "bet_75": 0.8},
            "KK": {"fold": 1.0},
        },
    )
    range_ = RangeWithFreqs.from_string("AA, KK")
    spot = SimpleNamespace(rvr_mode=True, hero_player=1, ranges=(range_, range_))
    state = SimpleNamespace(current_spot=spot)
    monkeypatch.setattr(rm, "_node_key_fields", lambda _s: (_BOARD, _HISTORY))
    monkeypatch.setattr(rm, "_current_tree_snapshot", lambda _s: object())
    monkeypatch.setattr(rm, "_matrix_player", lambda _s, _snap: 1)

    cells = rm._build_grid_summaries_rvr(state, result, range_, board=())
    by_class = {c.hand_class: c for c in cells}
    assert len(cells) == 169

    aa = by_class["AA"]
    kk = by_class["KK"]
    # AA on-path: rendered normally (no off-path flags).
    assert not aa.off_path and not aa.low_confidence
    # KK folded at an ancestor: SUPPRESSED with the folded reason.
    assert kk.off_path is True
    assert kk.off_path_reason == "folded"
    # The KK cell's tag is the em-dash and its tint is the folded-grey.
    assert rm._cell_tag(kk.summary, kk) == "—"
    assert opr.off_path_cell_css("folded") in rm._cell_style(kk.summary, kk)


# --------------------------------------------------------------------------- #
# 5. Live DOM render: the markers actually reach the page (nicegui User).
# --------------------------------------------------------------------------- #

pytest.importorskip("nicegui")

# ruff: noqa: E402
import pathlib  # noqa: E402

from nicegui.testing import User  # noqa: E402

pytest_plugins = [
    "nicegui.testing.general_fixtures",
    "nicegui.testing.user_plugin",
]


@pytest.fixture
def isolated_state_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    monkeypatch.setenv("POKER_SOLVER_STATE_DIR", str(tmp_path))
    return tmp_path


@dataclass
class _Reasons:
    """Stub callable returning a fixed per-class reason map."""

    mapping: dict[str, str | None]

    def __call__(self, *_a: Any, **_k: Any) -> dict[str, str | None]:
        return self.mapping


@pytest.mark.ui
@pytest.mark.nicegui_main_file("ui/app.py")
async def test_dom_emits_offpath_markers(
    user: User, isolated_state_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: a deep RvR node renders distinct folded / all-in / lowconf
    CSS markers in the live DOM (consistent with the preflop chart)."""
    from ui.state import RangeWithFreqs, get_state

    # Pin a deterministic per-class reason map so the render is reproducible
    # without a real solve: AA on-path, KK folded, QQ all-in, JJ low-conf.
    monkeypatch.setattr(
        rm,
        "_class_off_path_reasons",
        _Reasons(
            {
                "KK": "folded",
                "QQ": "all_in",
                "JJ": "deviation_low_conf",
            }
        ),
    )

    await user.open("/")
    state = get_state()
    state.current_spot.rvr_mode = True
    state.current_spot.ranges = (
        RangeWithFreqs.from_string("AA, KK, QQ, JJ"),
        RangeWithFreqs.from_string("AA"),
    )
    state.runner.rvr_result = RangeVsRangeNashResult(
        per_history_strategy={"AsAh|2h7dTc|f|b100": [0.0, 1.0]},
        per_class_strategy={
            "AA": {"check": 0.2, "bet_75": 0.8},
            "KK": {"fold": 1.0},
            "QQ": {"all_in": 1.0},
            "JJ": {"check": 0.5, "bet_75": 0.5},
        },
    )
    state.runner.status = "done"
    await user.open("/")

    folded = user.find(marker="range-matrix-cell-folded").elements
    all_in = user.find(marker="range-matrix-cell-allin").elements
    low_conf = user.find(marker="range-matrix-cell-lowconf").elements
    off_path = user.find(marker="range-matrix-cell-offpath").elements

    assert len(folded) >= 1, "folded class must emit range-matrix-cell-folded"
    assert len(all_in) >= 1, "all-in class must emit range-matrix-cell-allin"
    assert len(low_conf) >= 1, "low-conf class must emit range-matrix-cell-lowconf"
    # folded + all_in are both SUPPRESSED -> both carry the offpath marker, but
    # via DIFFERENT reason markers (the core consistency-with-preflop ask).
    assert len(off_path) >= 2
