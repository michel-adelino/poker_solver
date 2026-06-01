"""Tests for POSTFLOP off-path detection + cleaning (data layer, no GUI).

Mirrors ``tests/test_preflop_offpath.py`` but PER-COMBO, board-aware, and
STREET-AWARE, and implements the SAME SHOW-RESIDUAL policy so preflop / flop /
turn / river are consistent.

SHOW-RESIDUAL is the central property under test. A solver's strategy at a node
is a BEST-RESPONSE to the range that ARRIVES there, not a fixed property of the
hand. So the engine's residual off the displayed line is informative and is
KEPT — only combos that are genuinely OUT OF HAND are suppressed:

  * a LITERAL FOLD at a same-street ancestor (``folded``) -> suppressed,
  * an ALL-IN at an ancestor (``all_in``) -> suppressed,
  * a board-BLOCKED combo (``blocked``) -> suppressed,
  * EVERYTHING ELSE shows the residual: on-path (``None``); a SAME-STREET
    non-terminal deviation (checked / called / bet-different to reach here)
    -> ``deviation_low_conf``; and ALL CROSS-STREET cases (a new community card
    is a new decision) -> ``cross_street_low_conf``. Both ``*_low_conf`` reasons
    KEEP the real strategy and are merely dimmed by the UI.

Key grammar (REAL engine format, verified byte-for-byte against
``crates/cfr_core`` — e.g. ``"KcAh|2d5s7cKhAs|r|"``):
  * FOUR single-``|`` fields: ``"<hole>|<board>|<street>|<history>"``.
  * ``<street>`` is a single token: ``f`` flop, ``t`` turn, ``r`` river.
  * ``<history>`` is ``"/".join("".join(tokens) for tokens in all_streets)``;
    within a street tokens are concatenated with NO separator (``x``=check,
    ``c``=call, ``b<amt>``=bet, ``r<amt>``=raise, ``A``=all-in); ``"/"``
    separates completed streets. ``history.count("/")`` == # completed streets.
  * OOP acts first each street; the actor alternates per in-street token; a
    ``"/"`` resets to OOP. Hero is OOP throughout (acts first each street).
  * the per-history value is a positional probability LIST: index 0 is the
    passive action (check first-to-act / fold when facing a bet); when facing a
    bet index 1 is call; the rest are bet/raise sizes ascending.

A turn-rooted subgame uses a 4-card board on the turn (street ``t``) and a
5-card board on the river (street ``r``); the river card is interleaved into the
SORTED board string, so river boards differ per run-out. The synthetic fixtures
below pick concrete sorted boards consistent with that.
"""

from __future__ import annotations

import copy

import pytest

from poker_solver.postflop_offpath import (
    REASON_ALL_IN,
    REASON_BLOCKED,
    REASON_CROSS_STREET_LOW_CONF,
    REASON_DEVIATION_LOW_CONF,
    REASON_FOLDED,
    clean_off_path,
    low_confidence_map,
    mark_off_path,
    mark_off_path_with_reason,
)

# All the SUPPRESS reasons (the combo is OUT OF HAND -> cleaned to fold/zero).
_SUPPRESS = {REASON_FOLDED, REASON_ALL_IN, REASON_BLOCKED}

# Flop board (3 cards, street "f"); the turn card (4th) is interleaved into the
# sorted turn board below.
FLOP = "2h7dTc"


def _k(hole: str, board: str, street: str, hist: str = "") -> str:
    """Build a REAL 4-field infoset key."""
    return f"{hole}|{board}|{street}|{hist}"


# --------------------------------------------------------------------------- #
# 1. ACCEPTANCE — SAME-STREET LITERAL FOLD (terminal) at an ANCESTOR: a combo
#    that folded 100% facing a bet at a same-street ancestor (``xb50``) is OUT
#    OF HAND at any deeper same-street node (``xb50b99``, where the line
#    phantom-continues) -> reason "folded", suppressed, cleaned to fold. This is
#    the ONLY same-street give-up that suppresses; a CALL (non-terminal) at the
#    same ancestor is a SHOWN deviation (contrast combo ``AcAd``), NOT a fold.
# --------------------------------------------------------------------------- #


def _same_street_fold_fixture():
    return {
        # flop root: OOP first-to-act [check, bet50]; both check.
        _k("AcAd", FLOP, "f"): [1.0, 0.0],
        _k("9h8h", FLOP, "f"): [1.0, 0.0],
        # xb50: OOP faces IP's bet [fold, call, raise]. AA CALLS (non-terminal);
        # junk FOLDS 100% (terminal -> out of hand).
        _k("AcAd", FLOP, "f", "xb50"): [0.0, 1.0, 0.0],  # AA calls -> deviation
        _k("9h8h", FLOP, "f", "xb50"): [1.0, 0.0, 0.0],  # junk FOLDS 100%
        # xb50b99: deeper SAME-street node (OOP "raised"). Phantom rows present
        # for both so the displayed node exists for the walk.
        _k("AcAd", FLOP, "f", "xb50b99"): [0.3, 0.7],
        _k("9h8h", FLOP, "f", "xb50b99"): [0.5, 0.5],
    }


def test_acceptance_same_street_literal_fold_suppressed():
    phs = _same_street_fold_fixture()
    hero_range = {"AcAd": 1.0, "9h8h": 1.0}

    out = mark_off_path_with_reason(
        phs, hero_range, board=FLOP, history="xb50b99"
    )
    # Junk FOLDED 100% at the same-street ancestor ``xb50`` -> OUT OF HAND at the
    # deeper ``xb50b99`` node.
    assert out["9h8h"] == REASON_FOLDED
    # AA only CALLED the ancestor (non-terminal) -> a SHOWN deviation, NOT a
    # fold; its reaching the deeper "raised" node is rare -> deviation_low_conf.
    assert out["AcAd"] == REASON_DEVIATION_LOW_CONF
    assert out["AcAd"] not in _SUPPRESS

    # mark_off_path -> True == "suppress (out of hand)" only for the folder.
    boolmap = mark_off_path(phs, hero_range, board=FLOP, history="xb50b99")
    assert boolmap["9h8h"] is True
    assert boolmap["AcAd"] is False

    # A suppressed row is NOT low-confidence; the shown deviation IS.
    lc = low_confidence_map(phs, hero_range, board=FLOP, history="xb50b99")
    assert lc["9h8h"] is False
    assert lc["AcAd"] is True

    # clean_off_path folds junk's row (index 0 = 1.0, rest 0.0); AA's shown
    # deviation residual is PRESERVED.
    cleaned = clean_off_path(phs, hero_range, board=FLOP)
    assert cleaned[_k("9h8h", FLOP, "f", "xb50b99")] == [1.0, 0.0]
    assert cleaned[_k("AcAd", FLOP, "f", "xb50b99")] == [0.3, 0.7]


# --------------------------------------------------------------------------- #
# 2. ACCEPTANCE — SAME-STREET CALL-CLOSED deviation: SHOW residual (NOT fold).
#    (REVERSAL vs the old behavior, which force-folded a called-closed line.)
#    Hero calls to close, then the line has the hero act AGAIN same-street — a
#    NON-TERMINAL deviation. The hand still has a decision -> show the residual,
#    flagged low-confidence; clean PRESERVES the residual [0.3, 0.7].
# --------------------------------------------------------------------------- #


def _called_closed_deviation_fixture():
    """The user's jam example. ``AcAd`` would JAM, but on this rare line it bet
    SMALL (``b50``, ~0.1%), got raised, CALLED to close — and now the line has
    it act AGAIN same-street (``r200``). A NON-TERMINAL deviation reached by a
    tiny same-street action: SHOW the residual ``[0.3, 0.7]`` (it correctly
    calls/raises here), NEVER force "all-in". ``KcKd`` jams the normal line and
    provides the reach-normalization denominator.
    """
    return {
        # flop root: OOP first [check, bet50]; AA almost never bets (~0.1%) — it
        # would normally jam a different line; KK takes the bet line in size.
        _k("AcAd", FLOP, "f"): [0.999, 0.001],
        _k("KcKd", FLOP, "f"): [0.0, 1.0],
        # b50r99: OOP faces IP's raise [fold, call, reraise]; AA CALLS 100%.
        _k("AcAd", FLOP, "f", "b50r99"): [0.0, 1.0, 0.0],
        _k("KcKd", FLOP, "f", "b50r99"): [0.0, 1.0, 0.0],
        # b50r99cb150: OOP faces IP's bet [fold, call, raise]; raises to r200.
        _k("AcAd", FLOP, "f", "b50r99cb150"): [0.0, 0.5, 0.5],
        _k("KcKd", FLOP, "f", "b50r99cb150"): [0.0, 0.5, 0.5],
        # b50r99cb150r200: deeper SAME-street deviation (OOP acts AGAIN after
        # its 100% call). A NON-TERMINAL deviation -> SHOW the residual.
        _k("AcAd", FLOP, "f", "b50r99cb150r200"): [0.3, 0.7],
        _k("KcKd", FLOP, "f", "b50r99cb150r200"): [0.3, 0.7],
    }


def test_acceptance_same_street_call_closed_deviation_preserved():
    phs = _called_closed_deviation_fixture()
    hero_range = {"AcAd": 1.0, "KcKd": 1.0}

    out = mark_off_path_with_reason(
        phs, hero_range, board=FLOP, history="b50r99cb150r200"
    )
    # Same-street NON-TERMINAL deviation (reached via a tiny same-street bet) ->
    # deviation_low_conf, NOT a suppress.
    assert out["AcAd"] == REASON_DEVIATION_LOW_CONF
    assert out["AcAd"] not in _SUPPRESS

    # NOT suppressed.
    boolmap = mark_off_path(
        phs, hero_range, board=FLOP, history="b50r99cb150r200"
    )
    assert boolmap["AcAd"] is False
    # Flagged low-confidence (dimmed, residual KEPT).
    lc = low_confidence_map(
        phs, hero_range, board=FLOP, history="b50r99cb150r200"
    )
    assert lc["AcAd"] is True

    # clean PRESERVES the real residual (the crux of the reversal).
    cleaned = clean_off_path(phs, hero_range, board=FLOP)
    assert cleaned[_k("AcAd", FLOP, "f", "b50r99cb150r200")] == [0.3, 0.7]


# --------------------------------------------------------------------------- #
# 3. ACCEPTANCE — SAME-STREET CHECK-CLOSED deviation: SHOW residual (NOT fold).
#    (REVERSAL vs the old ``checked_closed`` force-fold flag.) AA checks the
#    flop root 100%, then the SAME-street line has it act again after a check —
#    a NON-TERMINAL deviation. Show the residual; clean preserves it.
# --------------------------------------------------------------------------- #


def _checked_closed_deviation_fixture():
    """AA checks the flop root 100% (closing the bet option), faces IP's bet,
    and on this RARE line RAISES (~0.1%) — a NON-TERMINAL same-street deviation.
    At the deeper ``xb50b99`` node it has a real residual ``[0.3, 0.7]`` (it can
    correctly continue here); SHOW it, do not fold. QQ raises the same spot at
    full frequency (on-path) and is the normalization denominator. The legit
    ``xx/`` turn continuation stays ON-path for AA.
    """
    return {
        # flop root: OOP first-to-act [check, bet50]; both check 100%.
        _k("AcAd", FLOP, "f"): [1.0, 0.0],
        _k("QcQd", FLOP, "f"): [1.0, 0.0],
        # xb50: OOP faces IP's bet [fold, call, raise]; AA RARELY raises (~0.1%),
        # QQ raises in size (on-path).
        _k("AcAd", FLOP, "f", "xb50"): [0.0, 0.999, 0.001],
        _k("QcQd", FLOP, "f", "xb50"): [0.0, 0.0, 1.0],
        # xb50b99: deeper SAME-street deviation (OOP raised). Real residual.
        _k("AcAd", FLOP, "f", "xb50b99"): [0.3, 0.7],
        _k("QcQd", FLOP, "f", "xb50b99"): [0.5, 0.5],
        # xx/: check-check closed the flop -> turn root (new card). LEGIT.
        _k("AcAd", TURN, "t", "xx/"): [0.4, 0.6],
        _k("QcQd", TURN, "t", "xx/"): [0.4, 0.6],
    }


def test_acceptance_same_street_check_closed_deviation_preserved():
    phs = _checked_closed_deviation_fixture()
    hero_range = {"AcAd": 1.0, "QcQd": 1.0}

    # SAME-street deeper line where AA "raised" only rarely after checking 100%
    # -> a NON-TERMINAL deviation. Show the residual, flag low-confidence, NO
    # fold.
    out = mark_off_path_with_reason(
        phs, hero_range, board=FLOP, history="xb50b99"
    )
    assert out["AcAd"] == REASON_DEVIATION_LOW_CONF
    assert out["AcAd"] not in _SUPPRESS
    assert (
        mark_off_path(phs, hero_range, board=FLOP, history="xb50b99")["AcAd"]
        is False
    )

    # clean PRESERVES the residual (NOT folded).
    cleaned = clean_off_path(phs, hero_range, board=FLOP)
    assert cleaned[_k("AcAd", FLOP, "f", "xb50b99")] == [0.3, 0.7]

    # NEXT street: check-check legitimately continues. AA stays ON-path.
    nxt = mark_off_path_with_reason(phs, hero_range, board=TURN, history="xx/")
    assert nxt["AcAd"] is None
    assert cleaned[_k("AcAd", TURN, "t", "xx/")] == [0.4, 0.6]


# --------------------------------------------------------------------------- #
# 4. ACCEPTANCE — CROSS-STREET gutshot: a combo with LOW flop-continuation reach
#    legitimately reaches a TURN node (new card) and has a real non-fold
#    strategy there -> cross_street_low_conf, NOT suppressed; clean PRESERVES
#    the turn strategy. (A new community card is always a new decision.)
# --------------------------------------------------------------------------- #


# Turn board: flop "2h7dTc" + turn card "Js" -> SORTED "2h7dTcJs".
TURN = "2h7dTcJs"


def _cross_street_gutshot_fixture():
    """A gutshot continues the FLOP only rarely, then HITS the TURN.

    ``9h8h`` (a gutshot on this texture) continues the flop only rarely (its
    flop-continuation reach is tiny), but it legitimately reaches the TURN
    check-check root ``xx/`` (new card ``Js``) and there plays a REAL,
    differentiated strategy (bets the turn after the new card improves it). AA
    has full flop reach for contrast.

    To make the gutshot's CROSS-STREET reach the dominant small factor (not a
    same-street collapse), its tiny continuation is carried in the hero_range
    weight, while its within-street product on the turn is ~1 (its turn root is
    its own first decision, so within_street_reach == 1).
    """
    return {
        # ---- FLOP (street f) ----
        # root: OOP first-to-act [check, bet]. Both check (-> xx/ turn).
        _k("AcAd", FLOP, "f"): [1.0, 0.0],
        _k("9h8h", FLOP, "f"): [1.0, 0.0],
        # x: IP faces a check (skip for hero) — present so xx/ is reachable.
        _k("AcAd", FLOP, "f", "x"): [1.0, 0.0],
        _k("9h8h", FLOP, "f", "x"): [1.0, 0.0],
        # ---- TURN (street t, new card Js) ----
        # xx/: OOP first-to-act on the turn [check, bet]. REAL strategies.
        _k("AcAd", TURN, "t", "xx/"): [0.6, 0.4],
        _k("9h8h", TURN, "t", "xx/"): [0.3, 0.7],  # gutshot now BETS 70%
    }


def test_acceptance_cross_street_gutshot_preserved():
    phs = _cross_street_gutshot_fixture()
    # The gutshot only RARELY continued the flop: small hero-range weight is the
    # cross-street collapse signal (reach_to_street tiny, within_street ~1).
    hero_range = {"AcAd": 1.0, "9h8h": 0.001}

    out = mark_off_path_with_reason(phs, hero_range, board=TURN, history="xx/")
    # CROSS-STREET: NEVER suppressed; a new card is a new decision.
    assert out["9h8h"] == REASON_CROSS_STREET_LOW_CONF
    assert out["9h8h"] not in _SUPPRESS

    # mark_off_path: cross-street low-conf is NOT suppressed -> False.
    boolmap = mark_off_path(phs, hero_range, board=TURN, history="xx/")
    assert boolmap["9h8h"] is False
    # Flagged low-confidence (dimmed, residual KEPT).
    lc = low_confidence_map(phs, hero_range, board=TURN, history="xx/")
    assert lc["9h8h"] is True

    # clean_off_path PRESERVES the gutshot's real turn strategy (NOT overwritten
    # to fold). This is the crux of the policy.
    cleaned = clean_off_path(phs, hero_range, board=TURN)
    assert cleaned[_k("9h8h", TURN, "t", "xx/")] == [0.3, 0.7]
    # AA on-path untouched too.
    assert cleaned[_k("AcAd", TURN, "t", "xx/")] == [0.6, 0.4]


# --------------------------------------------------------------------------- #
# 5. ACCEPTANCE — SAME-STREET all-in: committed -> suppressed (reason all_in).
# --------------------------------------------------------------------------- #


def test_acceptance_all_in_same_street_suppressed():
    phs = {
        _k("AcAd", FLOP, "f"): [0.0, 1.0],
        # b50: IP node (skip for hero=OOP — not a gating node).
        _k("AcAd", FLOP, "f", "b50"): [0.0, 1.0],
        # b50r99: OOP faces a raise [fold, call, reraise]; AA shoves (recorded
        # as an ``A`` token next).
        _k("AcAd", FLOP, "f", "b50r99"): [0.0, 0.0, 1.0],
        # b50r99A: the all-in token; deeper node where AA committed.
        _k("AcAd", FLOP, "f", "b50r99A"): [0.5, 0.5],
    }
    hero_range = {"AcAd": 1.0}
    out = mark_off_path_with_reason(
        phs, hero_range, board=FLOP, history="b50r99A"
    )
    assert out["AcAd"] == REASON_ALL_IN
    assert (
        mark_off_path(phs, hero_range, board=FLOP, history="b50r99A")["AcAd"]
        is True
    )
    lc = low_confidence_map(phs, hero_range, board=FLOP, history="b50r99A")
    assert lc["AcAd"] is False  # suppressed, not dimmed


def test_all_in_cross_street_non_shove_not_suppressed():
    """A combo that shoves ~0% on the FLOP but continues legitimately to the
    TURN must NOT be suppressed on the turn (the prior module carried all_in
    across streets — wrong). No same-street all-in on the turn line."""
    phs = {
        # FLOP root: OOP first [check, bet]; AA checks 100% (no flop shove).
        _k("AcAd", FLOP, "f"): [1.0, 0.0],
        _k("AcAd", FLOP, "f", "x"): [1.0, 0.0],  # IP node (present for walk)
        # TURN root xx/ (new card): real non-fold strategy, no all-in token.
        _k("AcAd", TURN, "t", "xx/"): [0.4, 0.6],
    }
    hero_range = {"AcAd": 1.0}
    out = mark_off_path_with_reason(phs, hero_range, board=TURN, history="xx/")
    assert out["AcAd"] != REASON_ALL_IN
    assert out["AcAd"] is None  # full reach, on-path
    cleaned = clean_off_path(phs, hero_range, board=TURN)
    assert cleaned[_k("AcAd", TURN, "t", "xx/")] == [0.4, 0.6]


# --------------------------------------------------------------------------- #
# 6. ACCEPTANCE — board-blocked combo -> impossible -> suppressed (blocked).
# --------------------------------------------------------------------------- #


def test_acceptance_board_blocked_combo_suppressed():
    # ``Tc`` is on the flop board (``2h7dTc``); a combo holding it is impossible.
    phs = {
        _k("AcAd", FLOP, "f"): [0.0, 1.0],
        _k("TcTd", FLOP, "f"): [0.0, 1.0],  # blocked: Tc on board
    }
    hero_range = {"AcAd": 1.0, "TcTd": 1.0}
    out = mark_off_path_with_reason(phs, hero_range, board=FLOP, history="")
    assert out["TcTd"] == REASON_BLOCKED
    assert out["AcAd"] is None
    # Board may also be passed as a token sequence.
    out2 = mark_off_path_with_reason(
        phs,
        hero_range,
        board=["2h", "7d", "Tc"],
        history="",
    )
    assert out2["TcTd"] == REASON_BLOCKED
    # And it is a SUPPRESS.
    assert (
        mark_off_path(phs, hero_range, board=FLOP, history="")["TcTd"] is True
    )
    # blocked -> all-zero row (the combo cannot exist), not a fold row.
    cleaned = clean_off_path(phs, hero_range, board=FLOP)
    assert cleaned[_k("TcTd", FLOP, "f")] == [0.0, 0.0]


# --------------------------------------------------------------------------- #
# 7. low same-street reach: a near-zero-reach combo whose collapse is WITHIN the
#    current street SHOWS the residual (deviation_low_conf), NOT a fold.
# --------------------------------------------------------------------------- #


def test_low_reach_same_street_shows_residual():
    phs = {
        # root: OOP first [check, bet50]. AA bets, junk checks (rarely bets).
        _k("AcAd", FLOP, "f"): [0.0, 1.0],
        _k("9c8c", FLOP, "f"): [0.999, 0.001],  # bets ~0.1% same-street
        # b50 nodes (IP faces bet — skip for hero). Present for the walk.
        _k("AcAd", FLOP, "f", "b50"): [0.0, 1.0],
        _k("9c8c", FLOP, "f", "b50"): [0.0, 1.0],
        # b50b99: OOP faces a raise. Real residuals (NOT a 100% fold).
        _k("AcAd", FLOP, "f", "b50b99"): [0.2, 0.8],
        _k("9c8c", FLOP, "f", "b50b99"): [0.4, 0.6],
    }
    hero_range = {"AcAd": 1.0, "9c8c": 1.0}
    out = mark_off_path_with_reason(
        phs, hero_range, board=FLOP, history="b50b99"
    )
    # AA reached the bet line at ~1.0; 9c8c at ~0.001 (well below 0.5%). The
    # collapse is SAME-STREET but NON-TERMINAL (it bet a tiny bit) -> SHOW.
    assert out["AcAd"] is None
    assert out["9c8c"] == REASON_DEVIATION_LOW_CONF
    assert (
        mark_off_path(phs, hero_range, board=FLOP, history="b50b99")["9c8c"]
        is False
    )
    cleaned = clean_off_path(phs, hero_range, board=FLOP)
    assert cleaned[_k("9c8c", FLOP, "f", "b50b99")] == [0.4, 0.6]


# --------------------------------------------------------------------------- #
# 8. clean_off_path: SUPPRESS rows -> fold/zero; on-path AND deviations AND
#    cross-street rows untouched; INPUT NEVER MUTATED.
# --------------------------------------------------------------------------- #


def test_clean_off_path_suppresses_and_does_not_mutate_input():
    phs = _same_street_fold_fixture()
    hero_range = {"AcAd": 1.0, "9h8h": 1.0}

    snapshot = copy.deepcopy(phs)
    cleaned = clean_off_path(phs, hero_range, board=FLOP)

    # INPUT NOT MUTATED — byte-for-byte intact.
    assert phs == snapshot

    # Out-of-hand junk (folded at the ancestor) -> folded at the deeper node.
    assert cleaned[_k("9h8h", FLOP, "f", "xb50b99")] == [1.0, 0.0]
    # AA's shown same-street deviation -> residual preserved (NOT folded).
    assert cleaned[_k("AcAd", FLOP, "f", "xb50b99")] == [0.3, 0.7]
    # Result is a distinct object from the input.
    assert cleaned is not phs


def test_clean_off_path_preserves_cross_street_low_conf():
    """clean_off_path leaves a CROSS-STREET low-conf row INTACT (does NOT
    overwrite to fold)."""
    phs = _cross_street_gutshot_fixture()
    hero_range = {"AcAd": 1.0, "9h8h": 0.001}
    snapshot = copy.deepcopy(phs)

    cleaned = clean_off_path(phs, hero_range, board=TURN)
    assert phs == snapshot  # never mutated

    # The low-conf gutshot KEEPS its real turn strategy.
    assert cleaned[_k("9h8h", TURN, "t", "xx/")] == [0.3, 0.7]


def test_clean_off_path_preserves_same_street_deviation():
    """clean_off_path leaves a SAME-STREET non-terminal deviation INTACT."""
    phs = _called_closed_deviation_fixture()
    hero_range = {"AcAd": 1.0}
    snapshot = copy.deepcopy(phs)
    cleaned = clean_off_path(phs, hero_range, board=FLOP)
    assert phs == snapshot
    assert cleaned[_k("AcAd", FLOP, "f", "b50r99cb150r200")] == [0.3, 0.7]


def test_clean_off_path_returns_new_object():
    phs = {_k("AcAd", FLOP, "f"): [0.0, 1.0]}
    hero_range = {"AcAd": 1.0}
    cleaned = clean_off_path(phs, hero_range, board=FLOP)
    assert cleaned is not phs
    cleaned[_k("AcAd", FLOP, "f")][0] = 9.0  # mutate the copy
    assert phs[_k("AcAd", FLOP, "f")] == [0.0, 1.0]  # input unaffected


# --------------------------------------------------------------------------- #
# 9. FAIL-SAFE: a missing gating ancestor -> mark NOTHING for that node.
# --------------------------------------------------------------------------- #


def test_fail_safe_when_gating_node_missing():
    # Deep node present but its OOP-root ancestor is absent -> can't compute
    # reach -> mark nothing (every combo None).
    phs = {
        _k("AcAd", FLOP, "f", "b50b99"): [1.0, 0.0],
        _k("KcKd", FLOP, "f", "b50b99"): [0.0, 1.0],
        # NOTE: root "" missing -> walk fails safe.
    }
    hero_range = {"AcAd": 1.0, "KcKd": 1.0}
    out = mark_off_path_with_reason(
        phs, hero_range, board=FLOP, history="b50b99"
    )
    assert out == {"AcAd": None, "KcKd": None}


# --------------------------------------------------------------------------- #
# 10. API accessor: per_history_strategy_view default cleaned; clean=False raw;
#     raw .per_history_strategy unchanged after BOTH calls (raw-untouched).
# --------------------------------------------------------------------------- #


def test_per_history_strategy_view_default_clean_and_raw_untouched():
    from poker_solver.range_aggregator import RangeVsRangeNashResult

    phs = _same_street_fold_fixture()
    snapshot = copy.deepcopy(phs)
    res = RangeVsRangeNashResult(per_history_strategy=phs)
    hero_range = {"AcAd": 1.0, "9h8h": 1.0}

    # Default cleaned: same-street out-of-hand junk -> folded row; AA's shown
    # deviation -> residual preserved.
    cleaned = res.per_history_strategy_view(hero_range=hero_range)
    assert cleaned[_k("9h8h", FLOP, "f", "xb50b99")] == [1.0, 0.0]
    assert cleaned[_k("AcAd", FLOP, "f", "xb50b99")] == [0.3, 0.7]

    # clean=False: raw projection, off-path noise intact.
    raw = res.per_history_strategy_view(clean=False, hero_range=hero_range)
    assert raw[_k("9h8h", FLOP, "f", "xb50b99")] == [0.5, 0.5]

    # RAW ATTRIBUTE UNCHANGED after BOTH calls (the proof).
    assert res.per_history_strategy == snapshot

    # clean=False returns a per-row copy, not the attribute's own lists.
    raw[_k("9h8h", FLOP, "f", "xb50b99")][0] = 9.0
    assert res.per_history_strategy[_k("9h8h", FLOP, "f", "xb50b99")] == [
        0.5,
        0.5,
    ]


def test_per_history_strategy_view_default_hero_range_uniform():
    """With no explicit hero_range the view still cleans (uniform weights)."""
    from poker_solver.range_aggregator import RangeVsRangeNashResult

    phs = _same_street_fold_fixture()
    res = RangeVsRangeNashResult(per_history_strategy=phs)
    cleaned = res.per_history_strategy_view()  # no hero_range
    # Junk still suppressed "folded" (folded at the same-street ancestor).
    assert cleaned[_k("9h8h", FLOP, "f", "xb50b99")] == [1.0, 0.0]


def test_per_history_strategy_view_preserves_cross_street_low_conf():
    """The accessor inherits the SHOW-RESIDUAL behavior: a cross-street low-conf
    row is preserved (not folded) in the default cleaned view."""
    from poker_solver.range_aggregator import RangeVsRangeNashResult

    phs = _cross_street_gutshot_fixture()
    res = RangeVsRangeNashResult(per_history_strategy=phs)
    hero_range = {"AcAd": 1.0, "9h8h": 0.001}
    cleaned = res.per_history_strategy_view(hero_range=hero_range)
    assert cleaned[_k("9h8h", TURN, "t", "xx/")] == [0.3, 0.7]


# --------------------------------------------------------------------------- #
# 11. ONE small real river solve smoke: cleaning is raw-safe + a board-blocked
#     combo is suppressed. (Single small solve, within machine-safety limits.)
# --------------------------------------------------------------------------- #


def _river_config():
    from poker_solver.card import Card
    from poker_solver.hunl import HUNLConfig, Street

    board = tuple(Card.from_str(c) for c in ("2h", "7d", "Tc", "Js", "5c"))
    return HUNLConfig(
        starting_stack=4000,
        small_blind=50,
        big_blind=100,
        ante=0,
        starting_street=Street.RIVER,
        initial_board=board,
        initial_pot=2000,
        initial_contributions=(1000, 1000),
        initial_hole_cards=(),
        postflop_raise_cap=1,
        bet_size_fractions=(0.75,),
        include_all_in=False,
    )


@pytest.mark.slow
def test_real_river_solve_smoke():
    """A single small river solve: cleaning never mutates the raw mapping and a
    board-blocked combo is suppressed; row schemas are preserved."""
    from poker_solver.range_aggregator import solve_range_vs_range_nash

    cfg = _river_config()
    res = solve_range_vs_range_nash(
        cfg,
        hero_range=["AA", "KK", "QQ"],
        villain_range=["JJ", "TT", "99"],
        iterations=120,
        hero_player=1,  # hero OOP (acts first postflop)
        compute_exploitability_at_end=False,
    )
    phs = res.per_history_strategy
    assert phs, "solve produced no per_history_strategy"

    # The board is SORTED by card-int in the key, so recover it from a root key
    # rather than hardcoding the sort order (e.g. 5c sorts before 7d).
    root_keys = [k for k in phs if k.split("|")[3] == ""]
    assert root_keys, "no river-root keys found"
    board_str = root_keys[0].split("|")[1]
    assert len(board_str) == 10, f"expected a 5-card river board, got {board_str!r}"
    root_combos = [k.split("|")[0] for k in root_keys]
    assert root_combos, "no river-root combos found"
    hero_range = {c: 1.0 for c in root_combos}

    snapshot = copy.deepcopy(phs)
    cleaned = res.per_history_strategy_view(
        hero_range=hero_range, hero_is_oop=True
    )

    # Raw mapping NEVER mutated by the cleaned view.
    assert phs == snapshot

    # A combo holding a board card (e.g. one with Tc) is suppressed at the root.
    board_cards = {board_str[i : i + 2] for i in range(0, len(board_str), 2)}
    blocked = [
        c for c in root_combos if {c[:2], c[2:4]} & board_cards
    ]
    if blocked:
        marks = mark_off_path(phs, hero_range, board=board_str, history="")
        for c in blocked:
            assert marks[c] is True

    # Cleaning preserves row lengths (schema) for every key.
    for key, row in cleaned.items():
        assert len(row) == len(phs[key])

    # The cleaner is neither a no-op nor an over-folder: at least one root row
    # is preserved (an in-range combo keeps a real strategy), proving the
    # corrected key parsing reaches real solver output without folding the
    # whole node. (A pure-river subgame has no cross-street nodes; the
    # same-street/cross-street split is exercised by the synthetic tests.)
    root_rows_preserved = [
        cleaned[k] == phs[k] for k in root_keys if not (
            {k.split("|")[0][:2], k.split("|")[0][2:4]} & board_cards
        )
    ]
    assert any(root_rows_preserved), "cleaner over-folded every root row"
