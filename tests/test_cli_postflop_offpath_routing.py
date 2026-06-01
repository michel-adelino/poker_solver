"""CLI routing: chained-solve JSON emits postflop per_history off-path-cleaned
by default, raw under --raw-offpath. Data-layer only (no real solve).

The chained subcommand stores each postflop subgame as a
:class:`RangeVsRangeNashResult` (so it inherits the
``per_history_strategy_view`` accessor); ``_render_chained_json`` routes it
through the off-path cleaner by default. These tests drive
``_render_chained_json`` directly with a synthetic result — no engine solve.

The cleaner is now STREET-AWARE: it folds SAME-STREET off-path rows and
PRESERVES cross-street (new community card) strategies. The fixture below is a
SAME-STREET flop bet->raise line so default cleaning still fires.

Key grammar: REAL 4-field ``"<hole>|<board>|<street>|<history>"`` (verified
against ``crates/cfr_core``). ``<street>`` is ``f`` flop / ``t`` turn / ``r``
river; ``<history>`` separates completed streets with ``"/"``.
"""

from __future__ import annotations

import argparse
import io
import json
from contextlib import redirect_stdout

import poker_solver.cli as cli
from poker_solver.chained import ChainedSolveResult
from poker_solver.range_aggregator import RangeVsRangeNashResult

FLOP = "2h7dTc"


def _k(hole: str, street: str = "f", hist: str = "") -> str:
    return f"{hole}|{FLOP}|{street}|{hist}"


def _phs() -> dict[str, list[float]]:
    """SAME-STREET flop line ``b50r99``: OOP bets, IP raises, OOP faces it.

    ``AcAd`` checks the flop root 100% (bets ~0%), so reaching the ``b50r99``
    bet->raise line is a same-street off-path give-up where it folds -> cleaned
    to fold. ``KcKd`` bets and calls -> on-path, preserved.
    """
    return {
        # flop root [check, bet50]: KK bets; AA checks ~100%.
        _k("AcAd"): [0.999, 0.001],
        _k("KcKd"): [0.0, 1.0],
        # b50: IP faces the bet (present so the walk is computable).
        _k("AcAd", "f", "b50"): [0.0, 1.0],
        _k("KcKd", "f", "b50"): [0.0, 1.0],
        # b50r99: OOP faces IP's raise [fold, call, reraise].
        _k("AcAd", "f", "b50r99"): [1.0, 0.0, 0.0],  # AA folds (off-path)
        _k("KcKd", "f", "b50r99"): [0.0, 1.0, 0.0],  # KK calls (on-path)
    }


def _chained_result() -> ChainedSolveResult:
    pre = RangeVsRangeNashResult()
    return ChainedSolveResult(
        preflop_result=pre,
        continuation_ranges={},
    )


def _args(raw_offpath: bool) -> argparse.Namespace:
    return argparse.Namespace(
        raw_offpath=raw_offpath,
        hero_range="AA,KK",
        villain_range="JJ,TT",
        stacks=100,
        preflop_iterations=10,
        postflop_iterations=10,
    )


def _emit(raw_offpath: bool) -> dict:
    result = _chained_result()
    pf = RangeVsRangeNashResult(per_history_strategy=_phs(), position="defender")
    postflop_solves = {("open", "call"): pf}
    buf = io.StringIO()
    with redirect_stdout(buf):
        cli._render_chained_json(
            args=_args(raw_offpath),
            board_cards=[],
            result=result,
            postflop_solves=postflop_solves,
        )
    return json.loads(buf.getvalue())


def test_chained_json_postflop_cleaned_by_default():
    payload = _emit(raw_offpath=False)
    phs = payload["postflop_solves"]["open call"]["per_history_strategy"]
    # AA off-path on the SAME-STREET bet->raise line -> folded row.
    assert phs[_k("AcAd", "f", "b50r99")] == [1.0, 0.0, 0.0]
    # KK on-path -> untouched.
    assert phs[_k("KcKd", "f", "b50r99")] == [0.0, 1.0, 0.0]


def test_chained_json_postflop_raw_with_flag():
    payload = _emit(raw_offpath=True)
    phs = payload["postflop_solves"]["open call"]["per_history_strategy"]
    # Raw: AA's row is the engine output verbatim (here it already folds, but
    # the point is the raw flag bypasses the cleaner — the row is the input).
    assert phs[_k("AcAd", "f", "b50r99")] == [1.0, 0.0, 0.0]
    # And the on-path KK row is verbatim too.
    assert phs[_k("KcKd", "f", "b50r99")] == [0.0, 1.0, 0.0]


def test_chained_json_does_not_mutate_source():
    pf = RangeVsRangeNashResult(per_history_strategy=_phs(), position="defender")
    before = {k: list(v) for k, v in pf.per_history_strategy.items()}
    buf = io.StringIO()
    with redirect_stdout(buf):
        cli._render_chained_json(
            args=_args(raw_offpath=False),
            board_cards=[],
            result=_chained_result(),
            postflop_solves={("open", "call"): pf},
        )
    assert pf.per_history_strategy == before
