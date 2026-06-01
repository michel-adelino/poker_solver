"""GUI-agnostic POSTFLOP off-path detection + cleaning (per-combo, board-aware,
STREET-AWARE).

This module is the postflop analogue of :mod:`poker_solver.preflop_offpath`.
Where the preflop module works on per-HAND-CLASS line projections, the
postflop solver emits a per-(history, CONCRETE-COMBO) strategy
(``RangeVsRangeNashResult.per_history_strategy``), so off-path detection is
done PER COMBO, accounting for the board, and STREET BY STREET.

It has NO nicegui / AppState coupling: every public function takes the raw
``per_history_strategy`` mapping plus an explicit ``hero_range`` (the result
dataclass does NOT carry the range or board — verified empirically) and a
``board``, and returns plain dicts. The raw engine output is NEVER mutated;
``clean_off_path`` returns a fresh deep copy.

Why street-awareness (the bug this corrects)
--------------------------------------------
A combo has low/zero reach at a node either (a) because it took an action that
ENDED its involvement, or (b) because it only rarely took a CONTINUING action.
The right representation depends on whether a NEW COMMUNITY CARD has appeared
since the reach collapsed:

* **SAME-STREET off-path -> represent as FOLD.** No new card means the hand's
  situation is unchanged, so a node it shouldn't be at is a give-up. This
  covers fold-dominant / check-that-closed-the-street / call-that-closed /
  all-in at a SAME-STREET ancestor; AND "rare because of a same-street action".
* **CROSS-STREET -> NEVER force-fold; SHOW the engine's real strategy.** If the
  hand's reach collapsed on an EARLIER street but it legitimately (if rarely)
  continued to this street, the new board card(s) create a genuine new decision
  (e.g. a gutshot that lacked flop odds but HITS the turn must NOT be folded).
  Show the actual strategy; if its normalized reach at this node is tiny, MARK
  it ``rarely_reached`` (low-frequency / low-confidence) but keep the real
  action — do NOT overwrite to fold.

The PRIOR module carried ``folded`` / ``all_in`` ACROSS streets as a forced
fold — that was the bug. ALL fold-producing rules are now restricted to the
SAME street. Across a street boundary the only signal is low normalized reach,
and it produces a ``rarely_reached`` ANNOTATION, not a fold.

Data shapes (verified empirically against ``solve_range_vs_range_nash``)
------------------------------------------------------------------------
* ``per_history_strategy`` — ``{ infoset_key -> list[float] }`` where the key
  is FOUR single-``|`` fields ``"<hole>|<board>|<street>|<history>"``
  (the engine's lossless ``HUNLState.infoset_key`` format; verified
  byte-for-byte against ``crates/cfr_core``, e.g. ``"KcAh|2d5s7cKhAs|r|"``):

    - ``<hole>``  — the 4-char Rust hole-string ``rank+suit+rank+suit``
      (lowercase suit), sorted, e.g. ``"AsAc"`` (matches
      ``range_aggregator._hole_string_rust``).
    - ``<board>`` — the revealed board cards concatenated and SORTED by
      card-int, e.g. ``"2h7dTcJs"`` (turn, 4 cards) or ``"2h4d7dTcJs"``
      (river, 5 cards — the river card is interleaved, NOT appended).
    - ``<street>`` — a SINGLE street token: ``"p"`` preflop, ``"f"`` flop,
      ``"t"`` turn, ``"r"`` river, ``"s"`` showdown. This is the node's
      CURRENT street and the authoritative street source.
    - ``<history>`` — ``"/".join("".join(tokens) for tokens in all_streets)``:
      within a street tokens are CONCATENATED with no separator
      (``x``=check, ``c``=call, ``b<amt>``=bet, ``r<amt>``=raise, ``A``=all-in);
      ``"/"`` separates completed streets. So ``history.count("/")`` == the
      number of completed earlier streets == the node's street INDEX within
      this subgame, and the LAST ``"/"``-segment is the CURRENT-street body.

  The VALUE is a positional probability LIST (NOT a label->prob dict): index 0
  is the passive action (``check`` when first-to-act, ``fold`` when facing a
  bet); when facing a bet index 1 is ``call``; the remaining indices are
  bet/raise sizes in ascending order.

* ``hero_range`` — ``{ hole_str -> weight }`` keyed on the SAME 4-char
  hole-string that prefixes the infoset keys. Combos absent contribute 0.

* ``board`` — the board of the DISPLAYED node, either the concatenated string
  or a sequence of 2-char tokens. Used to select the node's keys and to
  identify board-blocked combos (hole cap board != emptyset -> reach 0).

Street model + reach attribution
---------------------------------
For a node N whose history has ``S = history.count("/")`` completed earlier
streets (so N is on street index ``S``):

* ``within_street_reach`` — the product of the hero's continuing-action
  probabilities over the hero's own gating decisions IN N's CURRENT street
  (the last ``"/"``-segment). These gating nodes share N's board + street
  token, so their keys are reconstructed directly.
* ``reach_to_street`` — the product over the hero's own gating decisions on
  EARLIER streets. Earlier-street gating nodes live on a SHORTER board (fewer
  revealed cards) under an earlier street token; their keys are resolved by a
  cardset-subset lookup against the keys actually present (boards are sorted,
  so the earlier-street board is the unique present board whose cardset is a
  subset of N's board for that street token + prefix history).
* full ``reach`` = ``hero_range_weight[combo] x reach_to_street x
  within_street_reach`` (size-agnostic at hero bet/raise: total aggression mass
  over every bet/raise index, not just the matched size — the same principle
  the preflop module adopted).

Off-path rules (per combo, at a target node)
---------------------------------------------
SAME-STREET -> clean to FOLD (reasons below). CROSS-STREET -> annotate only.

* :data:`REASON_FOLDED` — fold >= :data:`_DOMINANT_THRESHOLD` at a
  CURRENT-STREET ancestor. (Restricted to the current street — a hand that
  folded an earlier street simply has no later key on this line; if it somehow
  does, the new card means it is a genuine new decision, not a carried fold.)
* :data:`REASON_ALL_IN` — all-in >= threshold at a CURRENT-STREET ancestor.
* :data:`REASON_CHECKED_CLOSED` — a check that CLOSED the current street's
  betting at an ancestor where the line then has the hero act AGAIN on the
  SAME street.
* :data:`REASON_CALLED_CLOSED` — a call that CLOSED the current street's
  betting, likewise SAME-street only.
* :data:`REASON_LOW_REACH_SAME_STREET` — normalized reach below threshold and
  attributable to SAME-STREET play (``within_street_reach`` is the small
  factor while ``reach_to_street`` is normal). Also the reason for
  board-blocked combos (the blocking card is on N's CURRENT street).
* :data:`REASON_RARELY_REACHED` — normalized reach below threshold but the
  collapse is attributable to EARLIER streets (``reach_to_street`` is the small
  factor, ``within_street_reach`` is normal). This is a CROSS-STREET
  annotation: the strategy is REAL and is NOT folded.

FAIL-SAFE: any step that can't be computed (a prior node missing on the
history, a token that can't be resolved) returns ``None`` reach, and callers
mark NOTHING off-path for that combo/node. ``None`` never marks.

Public API
----------
* :func:`mark_off_path` — ``{key -> bool}`` where ``True`` means "should be
  CLEANED TO FOLD" (SAME-STREET off-path only). ``rarely_reached`` is NOT
  ``True`` here (it is annotate-only, never folded).
* :func:`mark_off_path_with_reason` — ``{key -> None | reason}`` (full
  taxonomy, including the cross-street ``rarely_reached`` annotation).
* :func:`clean_off_path` — a NEW deep-copied ``per_history_strategy`` with the
  SAME-STREET off-path rows overwritten to fold (index 0 = 1.0, rest 0.0);
  ``rarely_reached`` and on-path rows are left INTACT.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

# --------------------------------------------------------------------------- #
# Thresholds + reason codes
# --------------------------------------------------------------------------- #

# Fraction of total reach mass below which a combo is treated as off-path
# ("not in range") at the displayed node. 0.5% — matches the preflop module.
_OFF_PATH_REACH_FRACTION: float = 0.005

# Probability at/above which an action is treated as DOMINANT at an ancestor
# (fold / all-in / check-closed / call-closed). 0.99 — matches preflop.
_DOMINANT_THRESHOLD: float = 0.99

# Off-path reason codes (``None`` == on-path).
#
# SAME-STREET reasons (each maps to a FOLD clean):
REASON_FOLDED: str = "folded"
REASON_ALL_IN: str = "all_in"
REASON_CHECKED_CLOSED: str = "checked_closed"
REASON_CALLED_CLOSED: str = "called_closed"
REASON_LOW_REACH_SAME_STREET: str = "low_reach_same_street"

# CROSS-STREET reason (annotate-only; the strategy is REAL and NOT folded):
REASON_RARELY_REACHED: str = "rarely_reached"

# Backwards-compatible alias for the old generic low-reach code. It now denotes
# the SAME-STREET low-reach case (board-blocked / same-street collapse) so an
# external caller importing ``REASON_LOW_REACH`` keeps fold-producing semantics.
REASON_LOW_REACH: str = REASON_LOW_REACH_SAME_STREET

# The reasons that mean "clean this row to a fold" (SAME-STREET only).
_FOLD_REASONS: frozenset[str] = frozenset(
    {
        REASON_FOLDED,
        REASON_ALL_IN,
        REASON_CHECKED_CLOSED,
        REASON_CALLED_CLOSED,
        REASON_LOW_REACH_SAME_STREET,
    }
)

# --------------------------------------------------------------------------- #
# Key + history grammar
# --------------------------------------------------------------------------- #

_STREET_SEP: str = "/"  # separates completed streets within the history body

# A single action token within a street body: check / call / bet<amt> /
# raise<amt> / all-in (verified empirically; e.g. ``"xb1500"`` and trailing
# ``"A"``).
_TOKEN_RE = re.compile(r"x|c|b\d+|r\d+|A")

# Single street tokens in playing order; the ordinal lets us map a street INDEX
# (number of completed streets) to an earlier street's token.
_STREET_ORDER: tuple[str, ...] = ("p", "f", "t", "r", "s")


def _split_key(
    key: str,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Split an infoset key into ``(hole, board, street, history)``.

    Real engine format (lossless ``HUNLState.infoset_key``): FOUR single-``|``
    fields ``"<hole>|<board>|<street>|<history>"``. Verified byte-for-byte
    against ``crates/cfr_core`` (e.g. ``"KcAh|2d5s7cKhAs|r|"``).

    Returns ``(None, None, None, None)`` when the key has fewer than four
    ``|``-delimited fields (defensive against malformed keys -> FAIL-SAFE).
    """
    parts = key.split("|")
    if len(parts) < 4:
        return (None, None, None, None)
    hole, board, street = parts[0], parts[1], parts[2]
    # The history's only delimiter is ``/`` and it never contains ``|``; if a
    # future format added trailing ``|`` fields, re-join them defensively.
    history = "|".join(parts[3:])
    return (hole, board, street, history)


def _make_key(hole: str, board: str, street: str, history: str) -> str:
    """Reassemble a 4-field infoset key."""
    return f"{hole}|{board}|{street}|{history}"


def _board_tokens(board: str | Sequence[str] | None) -> frozenset[str]:
    """Return the set of 2-char board card tokens.

    Accepts the concatenated string form (``"2h7dTcJs5c"``) or a sequence of
    2-char tokens (``["2h", "7d", ...]``). Empty / ``None`` -> empty set.
    """
    if board is None:
        return frozenset()
    if isinstance(board, str):
        s = board
        return frozenset(s[i : i + 2] for i in range(0, len(s) - 1, 2))
    return frozenset(str(t) for t in board)


def _hole_cards(hole: str) -> tuple[str, str] | None:
    """Split a 4-char hole-string into its two 2-char cards, or ``None``."""
    if len(hole) != 4:
        return None
    return (hole[:2], hole[2:4])


def _is_bet_token(token: str) -> bool:
    """``True`` for a bet / raise token (``b<amt>`` / ``r<amt>``)."""
    return bool(token) and token[0] in "br"


def _street_segments(history: str) -> list[str]:
    """Split a history body into per-street token bodies (on ``/``)."""
    return history.split(_STREET_SEP)


def _tokens(street_body: str) -> list[str]:
    """Tokenize a single street's action body."""
    return _TOKEN_RE.findall(street_body)


# --------------------------------------------------------------------------- #
# Actor model
# --------------------------------------------------------------------------- #
#
# Postflop the OUT-OF-POSITION player acts first on EVERY street; players
# alternate within a street; a new street (``/``) resets the actor to OOP. So
# at a node the actor is OOP when the number of action tokens IN THE CURRENT
# STREET is even, IP when odd (``""`` -> OOP, ``"x"`` -> IP, ``"b666"`` -> IP,
# ``"b666b3996"`` -> OOP, ...). The hero's seat is supplied by ``hero_is_oop``.


def _actor_is_oop_at(tokens_so_far_in_street: int) -> bool:
    """OOP acts when an even number of tokens precede this decision."""
    return tokens_so_far_in_street % 2 == 0


def _node_is_facing_bet(prev_tokens_in_street: list[str]) -> bool:
    """``True`` when the immediately preceding in-street token is a bet/raise.

    A node "faces a bet" when the last action in the current street was an
    aggressive action (bet/raise/all-in) not yet answered — the actor must
    fold / call / raise. With no preceding in-street token (or a passive last
    action) the actor is first-to-act / the betting was passive, so index 0 is
    a CHECK, not a fold.
    """
    if not prev_tokens_in_street:
        return False
    last = prev_tokens_in_street[-1]
    return _is_bet_token(last) or last == "A"


# --------------------------------------------------------------------------- #
# Positional action-index helpers
# --------------------------------------------------------------------------- #
#
# Values are positional probability LISTS:
#   * first-to-act (not facing a bet): [check, bet_1, bet_2, ...]
#   * facing a bet:                    [fold,  call,  raise_1, ...]


def _passive_index() -> int:
    """Index of the passive action (check or fold) — always 0."""
    return 0


def _call_index() -> int:
    """Index of the call action at a facing-bet node — always 1."""
    return 1


def _aggressive_indices(n_labels: int, facing_bet: bool) -> list[int]:
    """Indices of the bet/raise actions in a node's probability list."""
    start = 2 if facing_bet else 1
    return list(range(start, n_labels))


# --------------------------------------------------------------------------- #
# Earlier-street board resolution (cardset-subset lookup)
# --------------------------------------------------------------------------- #


def _cardset(board: str) -> frozenset[str]:
    """The set of 2-char card tokens in a concatenated board string."""
    return frozenset(board[i : i + 2] for i in range(0, len(board) - 1, 2))


def _build_board_index(
    per_history_strategy: Mapping[str, Sequence[float]],
) -> dict[tuple[str, str, str], list[str]]:
    """Index ``(hole, street, history) -> [board, ...]`` over all keys.

    Used to resolve an EARLIER-street gating node's board: the board is not a
    string-prefix of N's (sorted) board, so we look up which present board has
    that combo at that ``(street, prefix-history)`` and pick the one whose
    cardset is a subset of N's board. The index makes the lookup cheap per node.
    """
    idx: dict[tuple[str, str, str], list[str]] = {}
    for key in per_history_strategy:
        hole, board, street, history = _split_key(key)
        if hole is None:
            continue
        idx.setdefault((hole, street, history), []).append(board)  # type: ignore[arg-type]
    return idx


def _earlier_street_token(node_street: str, streets_back: int) -> str | None:
    """The street token ``streets_back`` streets before ``node_street``.

    ``streets_back == 0`` returns ``node_street`` itself. Returns ``None`` when
    the offset runs before preflop or the node street is unknown.
    """
    try:
        pos = _STREET_ORDER.index(node_street)
    except ValueError:
        return None
    earlier = pos - streets_back
    if earlier < 0:
        return None
    return _STREET_ORDER[earlier]


def _resolve_gating_key(
    *,
    combo: str,
    node_board: str,
    node_board_set: frozenset[str],
    node_street: str,
    segment_idx: int,
    target_street_idx: int,
    prefix_hist: str,
    board_index: dict[tuple[str, str, str], list[str]],
) -> str | None:
    """Reconstruct a gating-ancestor's infoset key.

    For a CURRENT-street ancestor (``segment_idx == target_street_idx``) the
    board + street are N's own. For an EARLIER-street ancestor the board is
    shorter; we look up the present board for ``(combo, earlier_street,
    prefix_hist)`` whose cardset is a subset of N's board (boards are sorted, so
    the earlier-street board is not a string-prefix and must be matched by
    cardset). Returns ``None`` when no such key is present (FAIL-SAFE).
    """
    if segment_idx == target_street_idx:
        return _make_key(combo, node_board, node_street, prefix_hist)

    streets_back = target_street_idx - segment_idx
    street = _earlier_street_token(node_street, streets_back)
    if street is None:
        return None
    candidates = board_index.get((combo, street, prefix_hist))
    if not candidates:
        return None
    for cand_board in candidates:
        if _cardset(cand_board) <= node_board_set:
            return _make_key(combo, cand_board, street, prefix_hist)
    return None


# --------------------------------------------------------------------------- #
# Reach + reason walk (single pass per combo)
# --------------------------------------------------------------------------- #


def reach_and_reason(
    per_history_strategy: Mapping[str, Sequence[float]] | None,
    combo: str,
    board: str,
    target_history: str,
    *,
    hero_is_oop: bool,
    target_street: str | None = None,
    board_index: dict[tuple[str, str, str], list[str]] | None = None,
) -> tuple[float, float, str | None] | None:
    """Walk the hero's line once; return ``(within, to_street, same_block)``.

    Single pass over the HERO's OWN ancestor decision nodes on
    ``target_history``. Returns:

    * ``within_street_reach`` — product of hero continuing probabilities over
      gating nodes IN the target (current) street segment.
    * ``reach_to_street`` — product over gating nodes on EARLIER streets.
    * ``same_street_block`` — the SAME-STREET dominant block reason, or
      ``None``. Only CURRENT-street fold / all-in / check-closed / call-closed
      are reported (these clean to a fold). NO reason carries across streets.

    full reach = ``within_street_reach x reach_to_street`` (x hero weight at the
    caller). Returns ``None`` (FAIL-SAFE) when the walk can't be completed (a
    gating node missing from the map or a row with the wrong shape).

    ``target_street`` is the node's own street token (``"f"``/``"t"``/``"r"``);
    when ``None`` it is inferred from the board's card count (3->flop, 4->turn,
    5->river). ``board_index`` is the prebuilt earlier-street resolver; when
    ``None`` it is built from ``per_history_strategy``.
    """
    if per_history_strategy is None:
        return None
    if board_index is None:
        board_index = _build_board_index(per_history_strategy)

    board_set = _board_tokens(board)
    target_streets = _street_segments(target_history)
    target_street_idx = len(target_streets) - 1

    node_street = target_street
    if node_street is None:
        ncards = len(board_set)
        node_street = {3: "f", 4: "t", 5: "r"}.get(ncards, "r")

    within = 1.0
    to_street = 1.0
    same_street_block: str | None = None

    for s_idx, street_body in enumerate(target_streets):
        toks = _tokens(street_body)
        is_current_street = s_idx == target_street_idx
        for t_idx, tok in enumerate(toks):
            actor_is_oop = _actor_is_oop_at(t_idx)
            if actor_is_oop != hero_is_oop:
                continue  # opponent's decision — defines the line, not reach

            prefix_streets = list(target_streets[:s_idx])
            prefix_streets.append("".join(toks[:t_idx]))
            prefix_hist = _STREET_SEP.join(prefix_streets)
            node_key = _resolve_gating_key(
                combo=combo,
                node_board=board,
                node_board_set=board_set,
                node_street=node_street,
                segment_idx=s_idx,
                target_street_idx=target_street_idx,
                prefix_hist=prefix_hist,
                board_index=board_index,
            )
            row = (
                per_history_strategy.get(node_key)
                if node_key is not None
                else None
            )
            if row is None or len(row) == 0:
                return None  # FAIL-SAFE: gating node missing / terminal
            facing_bet = _node_is_facing_bet(toks[:t_idx])

            # Does the hero act AGAIN later in THIS SAME street on this line?
            later_hero_same_street = any(
                _actor_is_oop_at(j) == hero_is_oop
                for j in range(t_idx + 1, len(toks))
            )

            # --- SAME-STREET dominance checks (current street only) ---------
            # Per-node priority: folded > all_in > checked_closed >
            # called_closed. NO block carries across streets — earlier-street
            # passive closes / folds / all-ins are NOT recorded; if the hand
            # nonetheless reached this later street, the new card makes it a
            # genuine decision (cross-street), not a carried fold.
            if is_current_street and same_street_block is None:
                pi = _passive_index()
                passive_p = row[pi] if pi < len(row) else 0.0
                agg = sum(
                    row[i] for i in _aggressive_indices(len(row), facing_bet)
                )
                if facing_bet:
                    fold_p = passive_p  # index 0 == fold when facing a bet
                    ci = _call_index()
                    call_p = row[ci] if ci < len(row) else 0.0
                    if fold_p >= _DOMINANT_THRESHOLD:
                        same_street_block = REASON_FOLDED
                    elif tok == "A" and agg >= _DOMINANT_THRESHOLD:
                        same_street_block = REASON_ALL_IN
                    elif (
                        later_hero_same_street
                        and call_p >= _DOMINANT_THRESHOLD
                    ):
                        same_street_block = REASON_CALLED_CLOSED
                else:
                    check_p = passive_p
                    if tok == "A" and agg >= _DOMINANT_THRESHOLD:
                        same_street_block = REASON_ALL_IN
                    elif (
                        later_hero_same_street
                        and check_p >= _DOMINANT_THRESHOLD
                    ):
                        same_street_block = REASON_CHECKED_CLOSED

            # --- Reach product (size-agnostic at hero's own bet/raise) ------
            if _is_bet_token(tok) or tok == "A":
                agg_idx = _aggressive_indices(len(row), facing_bet)
                step = sum(row[i] for i in agg_idx) if agg_idx else 0.0
            elif tok == "c":
                ci = _call_index()
                if facing_bet and ci < len(row):
                    step = row[ci]
                else:
                    pi = _passive_index()
                    step = row[pi] if pi < len(row) else 0.0
            else:  # check (x)
                pi = _passive_index()
                step = row[pi] if pi < len(row) else 0.0

            if is_current_street:
                within *= step
            else:
                to_street *= step

    return within, to_street, same_street_block


# --------------------------------------------------------------------------- #
# Public primitives
# --------------------------------------------------------------------------- #


def _board_blocked(combo: str, board_set: frozenset[str]) -> bool:
    """``True`` when either hole card of ``combo`` is on the board."""
    cards = _hole_cards(combo)
    if cards is None:
        return False
    c1, c2 = cards
    return c1 in board_set or c2 in board_set


def _combos_at(
    per_history_strategy: Mapping[str, Sequence[float]],
    board: str,
    history: str,
) -> list[str]:
    """Return the hole-strings present at node ``(board, history)`` in the map."""
    out: list[str] = []
    for key in per_history_strategy:
        hole, b, _street, h = _split_key(key)
        if hole is None:
            continue
        if b == board and h == history:
            out.append(hole)
    return out


def _node_street_for(
    per_history_strategy: Mapping[str, Sequence[float]],
    board: str,
    history: str,
) -> str | None:
    """Recover the street token for node ``(board, history)`` from a present key."""
    for key in per_history_strategy:
        hole, b, street, h = _split_key(key)
        if hole is None:
            continue
        if b == board and h == history:
            return street
    return None


def mark_off_path_with_reason(
    per_history_strategy: Mapping[str, Sequence[float]] | None,
    hero_range: Mapping[str, float] | None,
    *,
    board: str | Sequence[str],
    history: str,
    hero_is_oop: bool = True,
    combos: Sequence[str] | None = None,
    board_index: dict[tuple[str, str, str], list[str]] | None = None,
) -> dict[str, None | str]:
    """Return ``{combo -> reason}`` for one ``(board, history)`` node.

    ``reason`` is ``None`` (on-path) or an off-path code (see module docs). The
    SAME-STREET reasons (folded / all_in / checked_closed / called_closed /
    low_reach_same_street) mean "clean to fold"; the CROSS-STREET
    :data:`REASON_RARELY_REACHED` is an annotation only (the strategy is real).

    Both the reach signal and the dominance reason come from a SINGLE walk per
    combo via :func:`reach_and_reason`. FAIL-SAFE: if the walk is ``None`` for
    ANY combo, NOTHING is marked — every combo returns ``None``.

    ``board`` may be the concatenated string or a 2-char token sequence.
    ``combos`` defaults to the combos present at the node in the map.
    """
    board_str = (
        board if isinstance(board, str) else "".join(str(t) for t in board)
    )
    board_set = _board_tokens(board)
    if per_history_strategy is None:
        return {}
    if combos is None:
        combos = _combos_at(per_history_strategy, board_str, history)
    hero_range = hero_range or {}
    if board_index is None:
        board_index = _build_board_index(per_history_strategy)

    node_street = _node_street_for(per_history_strategy, board_str, history)

    # Number of completed earlier streets (== node's street index within the
    # subgame). > 0 means a NEW board card has appeared since the root.
    target_street_idx = history.count(_STREET_SEP)

    reaches: dict[str, float] = {}
    withins: dict[str, float] = {}
    block: dict[str, str | None] = {}
    for combo in combos:
        # Board-blocked combos have reach 0. The blocking card is on N's
        # CURRENT street, so this is a SAME-STREET impossibility -> fold.
        if _board_blocked(combo, board_set):
            reaches[combo] = 0.0
            withins[combo] = 0.0
            block[combo] = REASON_LOW_REACH_SAME_STREET
            continue
        rr = reach_and_reason(
            per_history_strategy,
            combo,
            board_str,
            history,
            hero_is_oop=hero_is_oop,
            target_street=node_street,
            board_index=board_index,
        )
        if rr is None:
            # Walk not computable -> mark nothing for the whole node.
            return {c: None for c in combos}
        within, to_street, reason = rr
        withins[combo] = within
        reaches[combo] = within * to_street * float(hero_range.get(combo, 0.0))
        block[combo] = reason

    # Normalize reach over combos NOT already SAME-STREET-blocked (a blocked
    # combo's partial product must not inflate the denominator).
    total = sum(reaches[c] for c in combos if block[c] is None)

    def _reason_for(combo: str) -> str | None:
        # A SAME-STREET dominant block (or board-block) folds outright.
        if block[combo] is not None:
            return block[combo]
        if total <= 0.0:
            # Degenerate: can't discriminate by reach. A genuinely zero-reach
            # combo is unreachable on the CURRENT street -> same-street fold.
            return (
                REASON_LOW_REACH_SAME_STREET if reaches[combo] <= 0.0 else None
            )
        if (reaches[combo] / total) >= _OFF_PATH_REACH_FRACTION:
            return None  # on-path
        # Low normalized reach: ATTRIBUTE it to same-street vs cross-street.
        # If the WITHIN-street product is itself the small factor, the collapse
        # happened on the current street with no new card -> fold. If instead
        # within-street play is normal (~1) but the hand barely GOT to this
        # street (reach_to_street is the small factor), the collapse is across
        # a street boundary -> a real-but-rare decision (annotate, do NOT fold).
        if target_street_idx <= 0:
            # No earlier street in this subgame -> any collapse is same-street.
            return REASON_LOW_REACH_SAME_STREET
        if withins[combo] < _OFF_PATH_REACH_FRACTION:
            return REASON_LOW_REACH_SAME_STREET
        return REASON_RARELY_REACHED

    return {c: _reason_for(c) for c in combos}


def mark_off_path(
    per_history_strategy: Mapping[str, Sequence[float]] | None,
    hero_range: Mapping[str, float] | None,
    *,
    board: str | Sequence[str],
    history: str,
    hero_is_oop: bool = True,
    combos: Sequence[str] | None = None,
    board_index: dict[tuple[str, str, str], list[str]] | None = None,
) -> dict[str, bool]:
    """Return ``{combo -> should_clean_to_fold}`` for one node.

    Derived from :func:`mark_off_path_with_reason`. ``True`` means the row
    should be CLEANED TO FOLD — i.e. a SAME-STREET off-path reason fired. The
    CROSS-STREET :data:`REASON_RARELY_REACHED` annotation is ``False`` here (it
    is never folded). On-path (``None``) is ``False``.

    FAIL-SAFE: when the walk isn't computable for any combo, nothing is marked.
    """
    reasons = mark_off_path_with_reason(
        per_history_strategy,
        hero_range,
        board=board,
        history=history,
        hero_is_oop=hero_is_oop,
        combos=combos,
        board_index=board_index,
    )
    return {c: (reason in _FOLD_REASONS) for c, reason in reasons.items()}


def _fold_overwrite(row: Sequence[float]) -> list[float]:
    """Return a fresh probability row folded 100% (index 0 = 1.0, rest 0.0).

    Index 0 is the passive/give-up action (fold when facing a bet, check
    otherwise) — the postflop analogue of the preflop fold-overwrite.
    """
    n = len(row)
    if n == 0:
        return []
    cleaned = [0.0] * n
    cleaned[0] = 1.0
    return cleaned


def clean_off_path(
    per_history_strategy: Mapping[str, Sequence[float]] | None,
    hero_range: Mapping[str, float] | None,
    *,
    board: str | Sequence[str],
    hero_is_oop: bool = True,
) -> dict[str, list[float]]:
    """Return a NEW deep-copied ``per_history_strategy`` with SAME-STREET
    off-path rows folded.

    Every node ``(board, history)`` is evaluated independently against its own
    street-aware reach/dominance walk. ONLY the SAME-STREET off-path rows
    (folded / all_in / checked_closed / called_closed / low_reach_same_street /
    board-blocked) are overwritten so index 0 (the passive/give-up action) is
    1.0 and the rest 0.0. CROSS-STREET ``rarely_reached`` rows and on-path rows
    are copied through UNCHANGED (the new board card makes them a genuine, if
    low-frequency, decision — folding them would be the very bug this corrects).

    NEVER mutates the input — the input mapping and its nested lists are left
    byte-for-byte intact; the result is a deep copy. Keeps the ``None``
    fail-safe (an empty / ``None`` input returns ``{}``).
    """
    if not per_history_strategy:
        return {}
    out: dict[str, list[float]] = {
        k: list(v) for k, v in per_history_strategy.items()
    }
    board_index = _build_board_index(per_history_strategy)

    # Group keys by (board, history) so each distinct node is walked once.
    # A history may be shared across boards (every river run-out shares
    # ``"xx/"``) and cleaning is board-specific, so the node identity is the
    # (board, history) pair. We walk EVERY present node — each is cleaned
    # against its OWN board (and street, recovered from the key).
    nodes: dict[tuple[str, str], list[str]] = {}
    node_streets: dict[tuple[str, str], str] = {}
    for key in out:
        hole, b, street, h = _split_key(key)
        if hole is None or b is None:
            continue
        nodes.setdefault((b, h), []).append(hole)
        node_streets.setdefault((b, h), street)  # type: ignore[arg-type]

    for (b, history), combos in nodes.items():
        off = mark_off_path(
            per_history_strategy,  # read marks from the RAW input (unmutated)
            hero_range,
            board=b,
            history=history,
            hero_is_oop=hero_is_oop,
            combos=combos,
            board_index=board_index,
        )
        node_street = node_streets.get((b, history))
        if node_street is None:
            continue
        for combo, is_off in off.items():
            if not is_off:
                continue
            node_key = _make_key(combo, b, node_street, history)
            if node_key in out:
                out[node_key] = _fold_overwrite(out[node_key])
    return out
