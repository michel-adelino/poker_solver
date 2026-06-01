"""GUI-agnostic POSTFLOP off-path detection + cleaning (per-combo, board-aware,
STREET-AWARE, SHOW-RESIDUAL).

This module is the postflop analogue of :mod:`poker_solver.preflop_offpath`
and now implements the SAME show-residual policy, so preflop / flop / turn /
river are consistent. Where the preflop module works on per-HAND-CLASS line
projections, the postflop solver emits a per-(history, CONCRETE-COMBO) strategy
(``RangeVsRangeNashResult.per_history_strategy``), so off-path detection is
done PER COMBO, accounting for the board, and STREET BY STREET.

It has NO nicegui / AppState coupling: every public function takes the raw
``per_history_strategy`` mapping plus an explicit ``hero_range`` (the result
dataclass does NOT carry the range or board — verified empirically) and a
``board``, and returns plain dicts. The raw engine output is NEVER mutated;
``clean_off_path`` returns a fresh deep copy.

Why SHOW-RESIDUAL (the policy this implements)
----------------------------------------------
A solver's strategy at a node is a BEST-RESPONSE to the range that ARRIVES
there, NOT a fixed property of the hand. Off the line the displayed node was
solved for, the arriving range differs, but the residual strategy the engine
computed is still informative — overwriting it with fold/all-in DISCARDS solver
output and is wrong. Concretely: a hand that would have JAMMED but instead bet
small and now faces a re-raise may correctly CALL (or fold) — forcing "all-in"
there contradicts the actual best-response. And a hand that gave up the flop
but reached the turn faces a NEW card == a NEW decision (a gutshot that bricked
the flop but hits the turn must NOT be folded). Real solvers (Pio / GTO+) do
exactly this.

So the only combos SUPPRESSED (their decision genuinely gone) are:

* **Literal FOLD at a SAME-STREET ancestor** (fold >= :data:`_DOMINANT_THRESHOLD`)
  -> the combo folded -> OUT OF HAND (:data:`REASON_FOLDED`).
* **ALL-IN at an ancestor** (all-in >= threshold) -> committed, no further
  voluntary action (:data:`REASON_ALL_IN`).
* **board-blocked** (hole card on the board) -> the combo is impossible
  (:data:`REASON_BLOCKED`).

EVERYTHING ELSE SHOWS THE RESIDUAL — on-path (``None``); a SAME-STREET
non-terminal deviation (checked / called to reach here, or low same-street
reach) -> :data:`REASON_DEVIATION_LOW_CONF`; and ALL CROSS-STREET cases (a new
community card is a genuine new decision) -> :data:`REASON_CROSS_STREET_LOW_CONF`.
The two ``*_low_conf`` reasons KEEP the real strategy; they are a low-confidence
HINT (the UI dims them and shows "rarely reached, low-confidence residual"),
NOT a fold.

The PRIOR module force-folded same-street fold / all_in / checked_closed /
called_closed / low-reach, and annotated cross-street as ``rarely_reached``.
The change here: a CHECK or CALL is a NON-TERMINAL deviation (the hand still has
a decision), so it now SHOWS the residual (dimmed if low reach) instead of being
overwritten to fold; only a literal fold / all-in / board-block suppresses.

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
SUPPRESS (clean to fold/zero) ONLY for a literal fold / all-in / board-block.
Everything else SHOWS the residual (dimmed when low-reach). Reason codes:

* :data:`REASON_FOLDED` — fold >= :data:`_DOMINANT_THRESHOLD` at a
  CURRENT-STREET ancestor. The combo folded -> OUT OF HAND -> SUPPRESS.
  (Restricted to the current street — a hand that folded an earlier street
  simply has no later key on this line; if it somehow does, the new card means
  it is a genuine new decision, not a carried fold.)
* :data:`REASON_ALL_IN` — all-in >= threshold at an ancestor. Committed, no
  further voluntary action -> SUPPRESS.
* :data:`REASON_BLOCKED` — a hole card is on the board, so the combo is
  impossible -> SUPPRESS (hide / zero).
* :data:`REASON_DEVIATION_LOW_CONF` — a SAME-STREET NON-TERMINAL deviation: the
  hero checked / called to reach this node, or its same-street reach is tiny.
  The hand STILL HAS A DECISION here, so the residual is KEPT and merely flagged
  low-confidence (the UI dims it). NOT a fold.
* :data:`REASON_CROSS_STREET_LOW_CONF` — normalized reach below threshold but
  the collapse is attributable to EARLIER streets (a new community card has
  appeared). The new card is a genuine new decision, so the residual is KEPT and
  flagged low-confidence. NOT a fold.

FAIL-SAFE: any step that can't be computed (a prior node missing on the
history, a token that can't be resolved) returns ``None`` reach, and callers
mark NOTHING off-path for that combo/node. ``None`` never marks.

Public API
----------
* :func:`mark_off_path` — ``{key -> bool}`` where ``True`` means SUPPRESS (the
  combo is OUT OF HAND): only :data:`REASON_FOLDED` / :data:`REASON_ALL_IN` /
  :data:`REASON_BLOCKED`. Deviations, cross-street and low-reach are ``False``
  (their residual is SHOWN).
* :func:`mark_off_path_with_reason` — ``{key -> None | reason}`` (full
  taxonomy). ``None`` == on-path; the ``*_low_conf`` reasons mean "shown but
  dimmed" (residual KEPT).
* :func:`low_confidence_map` — a parallel ``{key -> bool}`` queryable flag:
  ``True`` for the ``*_low_conf`` reasons (UI dims + "rarely reached,
  low-confidence residual"), ``False`` otherwise.
* :func:`clean_off_path` — a NEW deep-copied ``per_history_strategy`` that
  overwrites ONLY the SUPPRESS rows (folded / all_in -> index 0 = 1.0, rest 0.0;
  blocked -> zeroed). Deviations, cross-street and on-path rows are left INTACT
  (their residual is the solver's real best-response).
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
# SUPPRESS reasons — the combo is genuinely OUT OF HAND; clean_off_path
# overwrites the row (fold / all-in -> index-0=1.0; blocked -> zeroed):
REASON_FOLDED: str = "folded"  # literal fold (>=threshold) at a same-street node
REASON_ALL_IN: str = "all_in"  # committed all-in at an ancestor
REASON_BLOCKED: str = "blocked"  # a hole card is on the board -> impossible

# SHOW-RESIDUAL reasons — the hand STILL HAS A DECISION; clean_off_path KEEPS
# the engine's real best-response row, the UI just dims it (low confidence):
REASON_DEVIATION_LOW_CONF: str = "deviation_low_conf"  # same-street non-terminal
REASON_CROSS_STREET_LOW_CONF: str = "cross_street_low_conf"  # new community card

# The reasons that mean "the combo is OUT OF HAND" -> SUPPRESS (clean to
# fold/zero). Everything else (None / *_low_conf) SHOWS the residual.
_SUPPRESS_REASONS: frozenset[str] = frozenset(
    {
        REASON_FOLDED,
        REASON_ALL_IN,
        REASON_BLOCKED,
    }
)

# The reasons that mean "shown but DIMMED" (residual KEPT, low confidence).
_LOW_CONF_REASONS: frozenset[str] = frozenset(
    {
        REASON_DEVIATION_LOW_CONF,
        REASON_CROSS_STREET_LOW_CONF,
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
    """Walk the hero's line once; return ``(within, to_street, suppress)``.

    Single pass over the HERO's OWN ancestor decision nodes on
    ``target_history``. Returns:

    * ``within_street_reach`` — product of hero continuing probabilities over
      gating nodes IN the target (current) street segment.
    * ``reach_to_street`` — product over gating nodes on EARLIER streets.
    * ``suppress_reason`` — a SUPPRESS reason (the combo is OUT OF HAND), or
      ``None``. Only a literal FOLD (>=threshold) on the CURRENT street or an
      ALL-IN at any ancestor are reported here. A CHECK or CALL is a
      NON-TERMINAL deviation and is NEVER reported as a suppress reason — the
      hand still has a decision, so its residual is shown by the caller.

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
    suppress_reason: str | None = None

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

            # --- SUPPRESS checks (the combo is OUT OF HAND) -----------------
            # Only a LITERAL FOLD (current street) or an ALL-IN (any ancestor)
            # suppresses. A CHECK or a CALL is a NON-TERMINAL deviation — the
            # hand still has a decision, so it is NOT recorded here and its
            # residual is shown by the caller. Per-node priority: folded >
            # all_in. The fold rule is restricted to the current street (a fold
            # on an earlier street leaves no later key on this line; if the hand
            # somehow reached here, the new card is a genuine new decision).
            if suppress_reason is None:
                agg = sum(
                    row[i] for i in _aggressive_indices(len(row), facing_bet)
                )
                # ALL-IN at any ancestor (the ``A`` token is the hero shoving):
                if tok == "A" and agg >= _DOMINANT_THRESHOLD:
                    suppress_reason = REASON_ALL_IN
                # LITERAL FOLD on the CURRENT street (index 0 facing a bet):
                elif is_current_street and facing_bet:
                    pi = _passive_index()
                    fold_p = row[pi] if pi < len(row) else 0.0
                    if fold_p >= _DOMINANT_THRESHOLD:
                        suppress_reason = REASON_FOLDED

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

    return within, to_street, suppress_reason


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
    SUPPRESS reasons (folded / all_in / blocked) mean "clean to fold/zero — the
    combo is OUT OF HAND"; the SHOW-RESIDUAL reasons
    (:data:`REASON_DEVIATION_LOW_CONF`, :data:`REASON_CROSS_STREET_LOW_CONF`)
    KEEP the engine's real strategy and merely flag it low-confidence (dimmed).

    Both the reach signal and the suppress reason come from a SINGLE walk per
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
    suppress: dict[str, str | None] = {}
    for combo in combos:
        # Board-blocked combos are IMPOSSIBLE (a hole card is on the board) ->
        # SUPPRESS (the combo cannot exist), reason "blocked".
        if _board_blocked(combo, board_set):
            reaches[combo] = 0.0
            withins[combo] = 0.0
            suppress[combo] = REASON_BLOCKED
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
        suppress[combo] = reason

    # Normalize reach over combos NOT already SUPPRESSED (a suppressed combo's
    # partial product must not inflate the denominator).
    total = sum(reaches[c] for c in combos if suppress[c] is None)

    def _reason_for(combo: str) -> str | None:
        # A SUPPRESS reason (literal fold / all-in / board-block) wins outright.
        if suppress[combo] is not None:
            return suppress[combo]
        # Otherwise the hand STILL HAS A DECISION. Decide on-path vs a
        # SHOW-RESIDUAL low-confidence flag from normalized reach. The residual
        # is KEPT either way — only the confidence flag changes.
        if total <= 0.0:
            # Degenerate: can't discriminate by reach. A zero-reach combo that
            # was not suppressed still has a real residual here; flag it
            # low-confidence by street (cross-street if a new card appeared).
            if reaches[combo] > 0.0:
                return None
            return (
                REASON_CROSS_STREET_LOW_CONF
                if target_street_idx > 0
                else REASON_DEVIATION_LOW_CONF
            )
        if (reaches[combo] / total) >= _OFF_PATH_REACH_FRACTION:
            return None  # on-path
        # Low normalized reach: ATTRIBUTE the collapse to same-street vs
        # cross-street. If the WITHIN-street product is itself the small factor,
        # the collapse happened on the current street (a NON-TERMINAL deviation
        # — checked/called/bet-different to reach here) -> deviation_low_conf.
        # If instead within-street play is normal (~1) but the hand barely GOT
        # to this street (reach_to_street is the small factor), the collapse is
        # across a street boundary -> cross_street_low_conf. EITHER WAY the
        # residual is SHOWN (dimmed), NEVER folded.
        if target_street_idx <= 0:
            # No earlier street in this subgame -> any collapse is same-street.
            return REASON_DEVIATION_LOW_CONF
        if withins[combo] < _OFF_PATH_REACH_FRACTION:
            return REASON_DEVIATION_LOW_CONF
        return REASON_CROSS_STREET_LOW_CONF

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
    """Return ``{combo -> should_suppress}`` for one node.

    Derived from :func:`mark_off_path_with_reason`. ``True`` means SUPPRESS —
    the combo is OUT OF HAND, so the row is cleaned to fold/zero. Only a literal
    fold / all-in / board-block fires ``True``. A NON-TERMINAL deviation
    (:data:`REASON_DEVIATION_LOW_CONF`) and a CROSS-STREET decision
    (:data:`REASON_CROSS_STREET_LOW_CONF`) are ``False`` — their residual is
    SHOWN. On-path (``None``) is ``False``.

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
    return {c: (reason in _SUPPRESS_REASONS) for c, reason in reasons.items()}


def low_confidence_map(
    per_history_strategy: Mapping[str, Sequence[float]] | None,
    hero_range: Mapping[str, float] | None,
    *,
    board: str | Sequence[str],
    history: str,
    hero_is_oop: bool = True,
    combos: Sequence[str] | None = None,
    board_index: dict[tuple[str, str, str], list[str]] | None = None,
) -> dict[str, bool]:
    """Return ``{combo -> is_low_confidence}`` for one node.

    A queryable parallel flag for the UI: ``True`` when the residual is SHOWN
    but DIMMED — i.e. a ``*_low_conf`` reason fired (a same-street non-terminal
    deviation or a cross-street low-reach decision). The strategy is KEPT; the
    flag drives the UI dim + "rarely reached, low-confidence residual" hint.
    On-path (``None``) and SUPPRESS rows are ``False``.

    FAIL-SAFE: when the walk isn't computable for any combo, nothing is flagged.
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
    return {c: (reason in _LOW_CONF_REASONS) for c, reason in reasons.items()}


def _fold_overwrite(row: Sequence[float]) -> list[float]:
    """Return a fresh probability row folded 100% (index 0 = 1.0, rest 0.0).

    Index 0 is the passive/give-up action (fold when facing a bet, check
    otherwise) — the postflop analogue of the preflop fold-overwrite. Used for a
    literal FOLD and for an ALL-IN (both: no further voluntary action, the row
    collapses to the give-up index).
    """
    n = len(row)
    if n == 0:
        return []
    cleaned = [0.0] * n
    cleaned[0] = 1.0
    return cleaned


def _zero_overwrite(row: Sequence[float]) -> list[float]:
    """Return a fresh all-zero probability row (the combo is impossible).

    Used for a board-BLOCKED combo: a hole card is on the board, so the combo
    cannot exist and carries no probability mass at all.
    """
    return [0.0] * len(row)


# Per-suppress-reason row overwrite. Deviations / cross-street / on-path rows
# are NOT in this map — their residual is copied through unchanged.
_SUPPRESS_OVERWRITE = {
    REASON_FOLDED: _fold_overwrite,
    REASON_ALL_IN: _fold_overwrite,
    REASON_BLOCKED: _zero_overwrite,
}


def clean_off_path(
    per_history_strategy: Mapping[str, Sequence[float]] | None,
    hero_range: Mapping[str, float] | None,
    *,
    board: str | Sequence[str],
    hero_is_oop: bool = True,
) -> dict[str, list[float]]:
    """Return a NEW deep-copied ``per_history_strategy`` with only the
    OUT-OF-HAND rows overwritten.

    Every node ``(board, history)`` is evaluated independently against its own
    street-aware reach/suppress walk. ONLY the SUPPRESS rows are overwritten:

    * :data:`REASON_FOLDED` / :data:`REASON_ALL_IN` -> index 0 (the give-up /
      passive action) = 1.0, rest 0.0 (no further voluntary action).
    * :data:`REASON_BLOCKED` -> all zeros (the combo is impossible).

    The SHOW-RESIDUAL rows — a SAME-STREET non-terminal deviation
    (:data:`REASON_DEVIATION_LOW_CONF`), a CROSS-STREET decision
    (:data:`REASON_CROSS_STREET_LOW_CONF`), and on-path rows — are copied
    through UNCHANGED. Their residual is the solver's real best-response to the
    range that arrives off the displayed line; overwriting it would discard
    solver output and is the very thing this policy corrects (a check / call is
    a non-terminal deviation, a new community card is a new decision).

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
        reasons = mark_off_path_with_reason(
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
        for combo, reason in reasons.items():
            overwrite = _SUPPRESS_OVERWRITE.get(reason)  # type: ignore[arg-type]
            if overwrite is None:
                continue  # None / *_low_conf -> SHOW residual, leave intact
            node_key = _make_key(combo, b, node_street, history)
            if node_key in out:
                out[node_key] = overwrite(out[node_key])
    return out
