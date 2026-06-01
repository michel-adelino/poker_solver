"""Tests for POSTFLOP off-path detection + cleaning (data layer, no GUI).

Mirrors ``tests/test_preflop_offpath.py`` but PER-COMBO, board-aware, and
STREET-AWARE. Most assertions use SYNTHETIC ``per_history_strategy`` dicts for
determinism; one ``@pytest.mark.slow`` test runs a single small river solve.

Street-awareness is the central property under test: SAME-STREET off-path lines
clean to a fold; CROSS-STREET (a new community card appeared) lines are NEVER
force-folded — the engine's real strategy is shown, annotated ``rarely_reached``
when its normalized reach is tiny.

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
    REASON_CALLED_CLOSED,
    REASON_CHECKED_CLOSED,
    REASON_FOLDED,
    REASON_LOW_REACH_SAME_STREET,
    REASON_RARELY_REACHED,
    clean_off_path,
    mark_off_path,
    mark_off_path_with_reason,
)

# Flop board (3 cards, street "f"); the turn card (4th) is interleaved into the
# sorted turn board below.
FLOP = "2h7dTc"


def _k(hole: str, board: str, street: str, hist: str = "") -> str:
    """Build a REAL 4-field infoset key."""
    return f"{hole}|{board}|{street}|{hist}"


# --------------------------------------------------------------------------- #
# 1. ACCEPTANCE — SAME-STREET bet -> raise -> (give-up): cleaned to FOLD.
#    On-path flop action is check/give-up, but the displayed SAME-STREET line
#    shows the combo bet and face a raise (a rare same-street aggressive line,
#    still trash) -> off-path, cleaned to FOLD.
# --------------------------------------------------------------------------- #


def _same_street_bet_raise_fixture():
    """All nodes on the FLOP (street ``f``, board ``2h7dTc``), one street only.

    Hero (OOP) at the flop root checks 100% with junk ``9h8h``; AA bets. The
    SAME-STREET line ``b50r99`` (OOP bet, IP raised, OOP to act facing the
    raise) is a line ``9h8h`` only reaches by a rare same-street BET it almost
    never makes. At that facing-raise node junk folds 100% -> off-path FOLD.
    """
    return {
        # flop root: OOP first [check, bet50]. AA bets; 9h8h checks ~100%.
        _k("AcAd", FLOP, "f"): [0.0, 1.0],
        _k("9h8h", FLOP, "f"): [0.999, 0.001],  # bets ~0.1%
        # b50: IP faces the bet (skip for hero=OOP — not a gating node), but
        # rows are present so the walk to the next OOP node is computable.
        _k("AcAd", FLOP, "f", "b50"): [0.0, 1.0],
        _k("9h8h", FLOP, "f", "b50"): [0.0, 1.0],
        # b50r99: OOP faces IP's raise [fold, call, reraise].
        _k("AcAd", FLOP, "f", "b50r99"): [0.0, 1.0, 0.0],  # AA calls
        _k("9h8h", FLOP, "f", "b50r99"): [1.0, 0.0, 0.0],  # junk FOLDS 100%
    }


def test_acceptance_same_street_bet_raise_fold():
    phs = _same_street_bet_raise_fixture()
    hero_range = {"AcAd": 1.0, "9h8h": 1.0}

    out = mark_off_path_with_reason(
        phs, hero_range, board=FLOP, history="b50r99"
    )
    # Junk is off-path on the SAME-STREET bet->raise line. The folding combo
    # itself fires REASON_FOLDED; in any case it is a fold-producing reason,
    # never rarely_reached.
    assert out["9h8h"] in {REASON_FOLDED, REASON_LOW_REACH_SAME_STREET}
    assert out["9h8h"] != REASON_RARELY_REACHED
    assert out["AcAd"] is None

    # mark_off_path -> True == "clean to fold".
    boolmap = mark_off_path(phs, hero_range, board=FLOP, history="b50r99")
    assert boolmap["9h8h"] is True
    assert boolmap["AcAd"] is False

    # clean_off_path folds junk's row at this node.
    cleaned = clean_off_path(phs, hero_range, board=FLOP)
    assert cleaned[_k("9h8h", FLOP, "f", "b50r99")] == [1.0, 0.0, 0.0]


# --------------------------------------------------------------------------- #
# 2. ACCEPTANCE — CROSS-STREET gutshot: a combo with LOW flop-continuation
#    reach legitimately reaches a TURN node (new card) and has a real non-fold
#    strategy there -> NOT cleaned to fold; clean_off_path preserves its turn
#    strategy; the reason is rarely_reached (or None), NEVER a fold.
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

    Flop nodes (street ``f``, board ``2h7dTc``):
      * root ``""`` — OOP first-to-act [check, bet]. Both check (passive close
        path to the turn).
      * ``x``      — IP node (skipped for hero=OOP) but present for the walk.
    Turn nodes (street ``t``, board ``2h7dTcJs``):
      * ``xx/``    — OOP first-to-act on the turn [check, bet]. ``9h8h`` now
        BETS 70% (the gutshot improved); AA mixes. NON-fold, hand-specific.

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
    # CROSS-STREET: NEVER a fold-producing reason. It is rarely_reached (low
    # cross-street reach) or None (if above threshold) — but NOT a fold.
    assert out["9h8h"] in {REASON_RARELY_REACHED, None}
    assert out["9h8h"] not in {
        REASON_FOLDED,
        REASON_ALL_IN,
        REASON_CHECKED_CLOSED,
        REASON_CALLED_CLOSED,
        REASON_LOW_REACH_SAME_STREET,
    }
    # With this tiny weight it IS below the reach threshold -> rarely_reached.
    assert out["9h8h"] == REASON_RARELY_REACHED

    # mark_off_path: rarely_reached is NOT a fold -> False.
    boolmap = mark_off_path(phs, hero_range, board=TURN, history="xx/")
    assert boolmap["9h8h"] is False

    # clean_off_path PRESERVES the gutshot's real turn strategy (NOT overwritten
    # to fold). This is the crux of the corrected behavior.
    cleaned = clean_off_path(phs, hero_range, board=TURN)
    assert cleaned[_k("9h8h", TURN, "t", "xx/")] == [0.3, 0.7]
    # AA on-path untouched too.
    assert cleaned[_k("AcAd", TURN, "t", "xx/")] == [0.6, 0.4]


# --------------------------------------------------------------------------- #
# 3. WITHIN-STREET checked_closed / called_closed STILL fold (same-street),
#    and the legit NEXT-street continuation stays ON-path (preserved).
# --------------------------------------------------------------------------- #


def _checked_closed_fixture():
    """OOP first-to-act on the flop; AA checks 100% at the flop root.

    The SAME-street "somehow we raised and it got back to us" line is
    ``xb50b99`` (OOP checked, IP bet, OOP RAISED). Since AA checked 100% at the
    root, that same-street line is off-path ``checked_closed`` -> fold.

    But ``xx/`` (check-check closes the flop -> turn, new card Js) is the LEGIT
    continuation: AA's flop check is exactly right, so AA must be ON-path on the
    turn root ``xx/``.
    """
    return {
        # flop root: OOP first-to-act [check, bet50]; AA checks 100%, QQ bets.
        _k("AcAd", FLOP, "f"): [1.0, 0.0],
        _k("QcQd", FLOP, "f"): [0.0, 1.0],
        # xb50: OOP faces IP's bet [fold, call, raise]; rows present for both.
        _k("AcAd", FLOP, "f", "xb50"): [0.0, 0.0, 1.0],  # spurious AA raise row
        _k("QcQd", FLOP, "f", "xb50"): [0.0, 0.0, 1.0],
        # xb50b99: deeper SAME-street line (OOP raised). spurious AA row.
        _k("AcAd", FLOP, "f", "xb50b99"): [0.5, 0.5],
        _k("QcQd", FLOP, "f", "xb50b99"): [0.5, 0.5],
        # xx/: check-check closed the flop -> turn root (new card). LEGIT.
        _k("AcAd", TURN, "t", "xx/"): [0.3, 0.7],
        _k("QcQd", TURN, "t", "xx/"): [0.3, 0.7],
    }


def test_checked_closed_within_street_still_folds():
    phs = _checked_closed_fixture()
    hero_range = {"AcAd": 1.0, "QcQd": 1.0}

    # SAME-street deeper line where AA "raised" after checking 100% -> off-path
    # checked_closed -> fold.
    same = mark_off_path_with_reason(
        phs, hero_range, board=FLOP, history="xb50b99"
    )
    assert same["AcAd"] == REASON_CHECKED_CLOSED
    assert (
        mark_off_path(phs, hero_range, board=FLOP, history="xb50b99")["AcAd"]
        is True
    )

    # NEXT street: check-check legitimately continues. AA must NOT be off-path.
    nxt = mark_off_path_with_reason(phs, hero_range, board=TURN, history="xx/")
    assert nxt["AcAd"] is None
    # And clean_off_path preserves it.
    cleaned = clean_off_path(phs, hero_range, board=TURN)
    assert cleaned[_k("AcAd", TURN, "t", "xx/")] == [0.3, 0.7]


def test_called_closed_within_street_still_folds():
    """A call that closed the street off-paths a deeper SAME-street raise.

    Hero BETS the flop first so the EARLIEST block is the call (not a root
    check). OOP decisions on ``b50r99cb150r200`` are idx0 (``b50`` bet — no
    checked_closed), idx2 (``c`` = call, closing), idx4 (``r200``). The phantom
    ``b50r99cb150r200`` has the hero acting AGAIN same-street after its 100%
    call -> ``called_closed`` -> fold. The legit continuation ``b50r99c/``
    (call closes -> turn, new card) must stay ON-path.
    """
    phs = {
        # flop root: OOP first [check, bet50]; AA bets 50.
        _k("AcAd", FLOP, "f"): [0.0, 1.0],
        # b50r99: OOP faces IP's raise [fold, call, reraise]; AA CALLS 100%.
        _k("AcAd", FLOP, "f", "b50r99"): [0.0, 1.0, 0.0],
        # b50r99cb150: phantom OOP-facing node (gating node for the idx4 walk).
        _k("AcAd", FLOP, "f", "b50r99cb150"): [0.0, 0.5, 0.5],
        # b50r99cb150r200: phantom deeper SAME-street (OOP "re-raised").
        _k("AcAd", FLOP, "f", "b50r99cb150r200"): [0.5, 0.5],
        # b50r99c/: AA called and closed -> turn root (LEGIT continuation).
        _k("AcAd", TURN, "t", "b50r99c/"): [0.3, 0.7],
    }
    hero_range = {"AcAd": 1.0}

    same = mark_off_path_with_reason(
        phs, hero_range, board=FLOP, history="b50r99cb150r200"
    )
    assert same["AcAd"] == REASON_CALLED_CLOSED

    nxt = mark_off_path_with_reason(
        phs, hero_range, board=TURN, history="b50r99c/"
    )
    assert nxt["AcAd"] is None
    cleaned = clean_off_path(phs, hero_range, board=TURN)
    assert cleaned[_k("AcAd", TURN, "t", "b50r99c/")] == [0.3, 0.7]


# --------------------------------------------------------------------------- #
# 4. all-in: SAME-STREET shove -> not-continuing (fold); a CROSS-STREET
#    non-shove fraction is NOT force-folded.
# --------------------------------------------------------------------------- #


def test_all_in_same_street_folds():
    """An all-in on the SAME street as the displayed node off-paths a deeper
    SAME-street decision -> fold."""
    phs = {
        _k("AcAd", FLOP, "f"): [0.0, 1.0],
        # b50: IP node (skip for hero=OOP — not a gating node).
        _k("AcAd", FLOP, "f", "b50"): [0.0, 1.0],
        # b50r99: OOP faces a raise [fold, call, reraise]; AA shoves (recorded
        # as an ``A`` token next).
        _k("AcAd", FLOP, "f", "b50r99"): [0.0, 0.0, 1.0],
        # b50r99A: the all-in token; deeper SAME-street node where AA committed.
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


def test_all_in_cross_street_non_shove_not_force_folded():
    """A combo that shoves a SMALL fraction on the FLOP but mostly continues
    legitimately to the TURN must NOT be force-folded on the turn (the prior
    module carried all_in across streets — that was the bug).

    ``AcAd`` here checks/continues the flop ~100% (shoves ~0% at the flop) and
    reaches the turn with a real strategy. There is NO same-street all-in on the
    turn line, so it must stay on-path / at worst rarely_reached, NEVER all_in.
    """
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
# 5. Board-blocked combo -> reach 0 -> off-path (same-street, folds).
# --------------------------------------------------------------------------- #


def test_board_blocked_combo_off_path():
    # ``Tc`` is on the flop board (``2h7dTc``); a combo holding it is impossible.
    phs = {
        _k("AcAd", FLOP, "f"): [0.0, 1.0],
        _k("TcTd", FLOP, "f"): [0.0, 1.0],  # blocked: Tc on board
    }
    hero_range = {"AcAd": 1.0, "TcTd": 1.0}
    out = mark_off_path_with_reason(phs, hero_range, board=FLOP, history="")
    assert out["TcTd"] == REASON_LOW_REACH_SAME_STREET
    assert out["AcAd"] is None
    # Board may also be passed as a token sequence.
    out2 = mark_off_path_with_reason(
        phs,
        hero_range,
        board=["2h", "7d", "Tc"],
        history="",
    )
    assert out2["TcTd"] == REASON_LOW_REACH_SAME_STREET
    # And it is fold-producing.
    assert (
        mark_off_path(phs, hero_range, board=FLOP, history="")["TcTd"] is True
    )


# --------------------------------------------------------------------------- #
# 6. low_reach_same_street: a near-zero-reach combo whose collapse is WITHIN the
#    current street is off-path (folds) at a deep SAME-street node.
# --------------------------------------------------------------------------- #


def test_low_reach_same_street_folds():
    phs = {
        # root: OOP first [check, bet50]. AA bets, junk checks (rarely bets).
        _k("AcAd", FLOP, "f"): [0.0, 1.0],
        _k("9c8c", FLOP, "f"): [0.999, 0.001],  # bets ~0.1% same-street
        # b50 nodes (IP faces bet — skip for hero). Present for the walk.
        _k("AcAd", FLOP, "f", "b50"): [0.0, 1.0],
        _k("9c8c", FLOP, "f", "b50"): [0.0, 1.0],
        # b50b99: OOP faces a raise. Both rows present.
        _k("AcAd", FLOP, "f", "b50b99"): [0.0, 1.0],
        _k("9c8c", FLOP, "f", "b50b99"): [0.0, 1.0],
    }
    hero_range = {"AcAd": 1.0, "9c8c": 1.0}
    out = mark_off_path_with_reason(
        phs, hero_range, board=FLOP, history="b50b99"
    )
    # AA reached the bet line at ~1.0; 9c8c at ~0.001 (well below 0.5%). The
    # collapse is SAME-STREET (within_street_reach is the small factor) -> fold.
    assert out["AcAd"] is None
    assert out["9c8c"] == REASON_LOW_REACH_SAME_STREET
    assert (
        mark_off_path(phs, hero_range, board=FLOP, history="b50b99")["9c8c"]
        is True
    )


# --------------------------------------------------------------------------- #
# 7. clean_off_path: SAME-street off-path -> fold=1.0; on-path AND cross-street
#    rarely_reached untouched; INPUT NEVER MUTATED.
# --------------------------------------------------------------------------- #


def test_clean_off_path_folds_same_street_and_does_not_mutate_input():
    phs = _same_street_bet_raise_fixture()
    hero_range = {"AcAd": 1.0, "9h8h": 1.0}

    snapshot = copy.deepcopy(phs)
    cleaned = clean_off_path(phs, hero_range, board=FLOP)

    # INPUT NOT MUTATED — byte-for-byte intact.
    assert phs == snapshot

    # Off-path junk at the same-street facing-raise node -> folded.
    assert cleaned[_k("9h8h", FLOP, "f", "b50r99")] == [1.0, 0.0, 0.0]
    # On-path AA -> untouched.
    assert cleaned[_k("AcAd", FLOP, "f", "b50r99")] == [0.0, 1.0, 0.0]
    # Result is a distinct object from the input.
    assert cleaned is not phs


def test_clean_off_path_preserves_cross_street_rarely_reached():
    """The corrected behavior: clean_off_path leaves a CROSS-STREET
    rarely_reached row INTACT (does NOT overwrite to fold)."""
    phs = _cross_street_gutshot_fixture()
    hero_range = {"AcAd": 1.0, "9h8h": 0.001}
    snapshot = copy.deepcopy(phs)

    cleaned = clean_off_path(phs, hero_range, board=TURN)
    assert phs == snapshot  # never mutated

    # The rarely_reached gutshot KEEPS its real turn strategy.
    assert cleaned[_k("9h8h", TURN, "t", "xx/")] == [0.3, 0.7]


def test_clean_off_path_returns_new_object():
    phs = {_k("AcAd", FLOP, "f"): [0.0, 1.0]}
    hero_range = {"AcAd": 1.0}
    cleaned = clean_off_path(phs, hero_range, board=FLOP)
    assert cleaned is not phs
    cleaned[_k("AcAd", FLOP, "f")][0] = 9.0  # mutate the copy
    assert phs[_k("AcAd", FLOP, "f")] == [0.0, 1.0]  # input unaffected


# --------------------------------------------------------------------------- #
# 8. FAIL-SAFE: a missing gating ancestor -> mark NOTHING for that node.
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
# 9. API accessor: per_history_strategy_view default cleaned; clean=False raw;
#    raw .per_history_strategy unchanged after BOTH calls (raw-untouched). Uses
#    the SAME-STREET bet->raise fixture so the off-path row is a same-street
#    fold (cleaned), exercising the accessor's clean_off_path path.
# --------------------------------------------------------------------------- #


def test_per_history_strategy_view_default_clean_and_raw_untouched():
    from poker_solver.range_aggregator import RangeVsRangeNashResult

    phs = _same_street_bet_raise_fixture()
    snapshot = copy.deepcopy(phs)
    res = RangeVsRangeNashResult(per_history_strategy=phs)
    hero_range = {"AcAd": 1.0, "9h8h": 1.0}

    # Default cleaned: same-street off-path junk -> folded row.
    cleaned = res.per_history_strategy_view(hero_range=hero_range)
    assert cleaned[_k("9h8h", FLOP, "f", "b50r99")] == [1.0, 0.0, 0.0]
    assert cleaned[_k("AcAd", FLOP, "f", "b50r99")] == [0.0, 1.0, 0.0]

    # clean=False: raw projection, off-path noise intact.
    raw = res.per_history_strategy_view(clean=False, hero_range=hero_range)
    assert raw[_k("9h8h", FLOP, "f", "b50r99")] == [1.0, 0.0, 0.0]

    # RAW ATTRIBUTE UNCHANGED after BOTH calls (the proof).
    assert res.per_history_strategy == snapshot

    # clean=False returns a per-row copy, not the attribute's own lists.
    raw[_k("9h8h", FLOP, "f", "b50r99")][0] = 9.0
    assert res.per_history_strategy[_k("9h8h", FLOP, "f", "b50r99")] == [
        1.0,
        0.0,
        0.0,
    ]


def test_per_history_strategy_view_default_hero_range_uniform():
    """With no explicit hero_range the view still cleans (uniform weights)."""
    from poker_solver.range_aggregator import RangeVsRangeNashResult

    phs = _same_street_bet_raise_fixture()
    res = RangeVsRangeNashResult(per_history_strategy=phs)
    cleaned = res.per_history_strategy_view()  # no hero_range
    # Junk still off-path "folded" (same-street) at the facing-raise node.
    assert cleaned[_k("9h8h", FLOP, "f", "b50r99")] == [1.0, 0.0, 0.0]


def test_per_history_strategy_view_preserves_cross_street_rarely_reached():
    """The accessor inherits the corrected behavior: a cross-street
    rarely_reached row is preserved (not folded) in the default cleaned view."""
    from poker_solver.range_aggregator import RangeVsRangeNashResult

    phs = _cross_street_gutshot_fixture()
    res = RangeVsRangeNashResult(per_history_strategy=phs)
    hero_range = {"AcAd": 1.0, "9h8h": 0.001}
    cleaned = res.per_history_strategy_view(hero_range=hero_range)
    assert cleaned[_k("9h8h", TURN, "t", "xx/")] == [0.3, 0.7]


# --------------------------------------------------------------------------- #
# 10. ONE small real river solve smoke: cleaning is raw-safe + a board-blocked
#     combo is off-path. (Single small solve, within machine-safety limits.)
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
    board-blocked combo is off-path; row schemas are preserved."""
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

    # A combo holding a board card (e.g. one with Tc) is off-path at the root.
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
