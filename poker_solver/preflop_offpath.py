"""GUI-agnostic preflop off-path classification + residual cleaning.

This module owns the *engine-agnostic* logic for classifying which preflop
hand classes are out of the hand at a given action node, and for producing a
cleaned per-line strategy table that overwrites ONLY the genuinely-out hands
(fold-/all-in-dominant) while PRESERVING the solver's residual strategy
everywhere else.

It was lifted out of the GUI-private ``ui/views/preflop_chart.py`` so the same
primitives back BOTH the chart widget (which classifies off-path cells, greys
the genuinely-out ones, and dims low-reach residuals) and a programmatic API
(:func:`strategy_table`). The module has NO nicegui / AppState coupling — every
public function takes a pure ``by_line`` dict (or the raw ``average_strategy``
mapping) and returns plain dicts.

SHOW-RESIDUAL policy (this is the load-bearing design decision)
---------------------------------------------------------------
A solver's strategy at a node is a BEST-RESPONSE to the range that ARRIVES
there, NOT a fixed property of the hand. Off the main line the arriving range
differs (a passive deviation caps/weakens villain, so aggression can be
correct), so the residual the solver computed is genuinely informative.
Overwriting it with a fixed "fold" discards what the solver computed and is
wrong. Real solvers (Pio/GTO+) SHOW the solved strategy everywhere and use
reach to dim/indicate which combos are actually there.

So we classify each hand by walking the displayed player's OWN ancestor
decision nodes (size-agnostic raise-mass crediting — a hand that raised ANY
size is on-path; see :func:`reach_and_reason`):

1. FOLD-dominant (fold ≥ :data:`_FOLD_DOMINANT_THRESHOLD`) at an ancestor ->
   the hand FOLDED and is out of the hand on this line -> suppress (grey, no
   strategy). Reason :data:`REASON_FOLDED`.
2. ALL-IN-dominant (all-in ≥ :data:`_ALL_IN_DOMINANT_THRESHOLD`) at an ancestor
   -> committed, no further decisions -> suppress. Reason :data:`REASON_ALL_IN`.
3. EVERYTHING ELSE (on-path, OR a NON-TERMINAL deviation — the hand
   called/limped/checked/bet-a-different-size to reach here) -> SHOW THE
   RESIDUAL STRATEGY. If its normalized reach at the node is below
   :data:`_OFF_PATH_REACH_FRACTION`, flag ``low_confidence=True`` so the UI
   DIMS it ("rarely reached on this line — low-confidence solver residual"),
   but KEEP THE REAL STRATEGY (reason :data:`REASON_DEVIATION_LOW_CONF`).
   On-path / healthy-reach deviations stay ``None`` (no reason).

ONLY rules 1 & 2 (literal fold / all-in dominance) suppress the strategy.
Calls / checks / size-deviations / low-reach -> show residual (dimmed when low
reach). Preflop is one street so there is no cross-street case.

Both signals come from a SINGLE walk per class (:func:`reach_and_reason`).
FAIL-SAFE: if that walk is ``None`` for ANY class on the line (a prior node
missing, e.g. a partial live snapshot), nothing is classified for that line.

Data shapes
-----------
* ``by_line`` — ``{ line -> { hand_class -> { action_label -> prob } } }``
  where ``line`` is the FULL history suffix (``"||p|"`` for the SB-open root,
  ``"||p|b200"`` for BB facing a 2bb open, ``"||p|b200r400r1000"`` for a
  4-bet node, …). This is the projection produced by
  :func:`project_by_line` (live solves) and by
  ``ui.blueprint_router.BlueprintRouter.extract_all_lines`` (blueprint
  routes); both share the exact same shape.
* ``average_strategy`` — the raw ``rust_out["average_strategy"]`` mapping
  ``"{hole_str}||p|<history>" -> [probs]`` (1326 kernel) or
  ``"{class_label}||p|<history>" -> [probs]`` (class169 kernel). This is the
  SOURCE OF TRUTH consumed by exploitability / blueprint generation /
  differential tests and is NEVER mutated by anything in this module.

Public API
----------
* :func:`mark_off_path_with_reason` — ``{hand_class -> reason}`` for one line.
  Reason taxonomy: ``None`` (on-path) / :data:`REASON_FOLDED` (terminal,
  suppress) / :data:`REASON_ALL_IN` (terminal, suppress) /
  :data:`REASON_DEVIATION_LOW_CONF` (shown-but-dimmed, KEEP the residual).
* :func:`low_confidence_signal` — parallel ``{hand_class -> bool}`` dim signal.
* :func:`mark_off_path` — ``{hand_class -> suppress}``; True ONLY for
  folded/all_in (terminal). Low-reach deviations -> False (shown).
* :func:`clean_off_path` — a NEW deep-copied ``by_line`` that overwrites ONLY
  folded -> fold(1.0) and all_in -> all-in(1.0); LEAVES the residual for
  everything else (deviations + low-reach). NEVER mutates input.
* :func:`project_by_line` — pure ``average_strategy`` -> ``by_line``.
* :func:`strategy_table` — one-call ``average_strategy`` -> ``by_line``,
  cleaned by default (``clean=True``, follows :func:`clean_off_path`).
"""

from __future__ import annotations

import copy
import re
from typing import Any

from poker_solver.card import RANKS

# --------------------------------------------------------------------------- #
# Hand-class / key parsing (engine key -> 169 class + history suffix)
# --------------------------------------------------------------------------- #
#
# The Rust binding ``_rust.solve_hunl_preflop_rvr`` emits strategy keys of the
# form ``"{hole_str}||p|<history>"`` where ``hole_str`` is the two-card pair in
# Rust's format (rank + suit chars). ``RANKS = "23456789TJQKA"``,
# ``SUITS = "shdc"`` per ``poker_solver/range_aggregator.py:_hole_string_rust``.
# The hole_str is exactly 4 characters; the suffix is everything after that.
#
# These helpers were moved here from ``ui/state.py`` so the pure projection
# (:func:`project_by_line`) is GUI-agnostic; ``ui/state.py`` re-exports them so
# its historical import surface stays intact.

_RANKS_RUST_ORDER: str = "23456789TJQKA"
_SUITS_RUST_ORDER: str = "shdc"
_PREFLOP_KEY_SEP: str = "||p|"


def hand_class_label(rank1: int, rank2: int, suited: bool) -> str:
    """Return the canonical hand-class label for two ranks + suited flag.

    Args:
        rank1: rank value in [2, 14] (Ace == 14).
        rank2: rank value in [2, 14].
        suited: ignored when ``rank1 == rank2`` (pairs are unsuited tokens).

    Returns:
        ``"AA"``, ``"AKs"``, ``"72o"``, etc. Higher rank always first.
    """
    if not (2 <= rank1 <= 14 and 2 <= rank2 <= 14):
        raise ValueError(f"ranks out of [2, 14]: {rank1}, {rank2}")
    hi, lo = max(rank1, rank2), min(rank1, rank2)
    hi_char = RANKS[hi - 2]
    lo_char = RANKS[lo - 2]
    if hi == lo:
        return f"{hi_char}{lo_char}"
    return f"{hi_char}{lo_char}{'s' if suited else 'o'}"


def _all_169_hand_classes() -> frozenset[str]:
    """The 169 canonical Pio hand-class labels (AA, AKs, AKo, ..., 22)."""
    out: set[str] = set()
    for r1 in range(2, 15):
        for r2 in range(2, 15):
            if r1 == r2:
                out.add(hand_class_label(r1, r2, suited=False))  # pair
            else:
                out.add(hand_class_label(r1, r2, suited=True))  # suited
                out.add(hand_class_label(r1, r2, suited=False))  # offsuit
    return frozenset(out)


_ALL_169_HAND_CLASSES: frozenset[str] = _all_169_hand_classes()


def _split_preflop_key(key: str) -> tuple[str | None, str]:
    """Split a Rust preflop key into (hole_str, history_suffix).

    Returns ``(None, "")`` when the key is malformed (doesn't start with a
    valid 4-char hole_str). Defensive — the engine emits well-formed keys but
    we tolerate noise so a bad key doesn't crash the projection.
    """
    if len(key) < 4:
        return (None, "")
    hole_str = key[:4]
    # Validate: 4 chars, rank/suit/rank/suit per RANKS_RUST_ORDER /
    # SUITS_RUST_ORDER.
    if not (
        hole_str[0] in _RANKS_RUST_ORDER
        and hole_str[1] in _SUITS_RUST_ORDER
        and hole_str[2] in _RANKS_RUST_ORDER
        and hole_str[3] in _SUITS_RUST_ORDER
    ):
        return (None, "")
    return (hole_str, key[4:])


def _hand_class_from_hole_str(hole_str: str) -> str | None:
    """Convert a Rust ``hole_str`` (e.g. "AsKh") to a hand-class label.

    Mirrors the inverse of ``poker_solver.range_aggregator._hole_string_rust``.
    Returns ``None`` on malformed input.
    """
    if len(hole_str) != 4:
        return None
    r1_char, s1_char = hole_str[0], hole_str[1]
    r2_char, s2_char = hole_str[2], hole_str[3]
    if (
        r1_char not in _RANKS_RUST_ORDER
        or r2_char not in _RANKS_RUST_ORDER
        or s1_char not in _SUITS_RUST_ORDER
        or s2_char not in _SUITS_RUST_ORDER
    ):
        return None
    r1 = _RANKS_RUST_ORDER.index(r1_char) + 2
    r2 = _RANKS_RUST_ORDER.index(r2_char) + 2
    suited = s1_char == s2_char
    if r1 == r2 and s1_char == s2_char:
        # Same card twice — malformed.
        return None
    return hand_class_label(r1, r2, suited)


def _split_class169_key(key: str) -> tuple[str | None, str]:
    """Split a class-169 engine key into (class_label, history_suffix).

    The ``solve_hunl_preflop_rvr_class169`` kernel emits keys of the form
    ``"<class_label>||p|<history>"`` (e.g. ``"AA||p|"`` for the SB AA root
    decision, ``"T4s||p|b400r1900A"`` for a deeper node). The class label is
    the standard Pio chart label (2 chars for a pair like ``"AA"``, 3 chars
    for ``"AKs"`` / ``"AKo"``). The history suffix returned here matches the
    ``"||p|<history>"`` shape that :func:`_split_preflop_key` returns for the
    1326 kernel, so both feed the same per-line projection unchanged.

    Returns ``(None, "")`` when the key lacks the separator or the prefix is
    not a recognized hand-class label (defensive against malformed keys).
    """
    idx = key.find(_PREFLOP_KEY_SEP)
    if idx < 0:
        return (None, "")
    cls = key[:idx]
    if cls not in _ALL_169_HAND_CLASSES:
        return (None, "")
    # Re-attach the separator so the suffix shape matches _split_preflop_key's
    # ``"||p|<history>"`` (the per-line projection keys on this exact suffix).
    return (cls, key[idx:])


def _action_labels_for_count(count: int) -> list[str]:
    """Build the default action-label list for a preflop tree.

    The Phase A engine emits actions in the canonical order
    ``fold, call/check, open_2, open_3, open_4, open_5, all_in``
    (per ``crates/cfr_core/src/preflop_rvr.rs``). Counts below the full menu
    drop the last entries; counts above add ``raise_*`` placeholders. This is
    a best-effort label set that the chart can display; the engine's true
    labels live in the Rust binding and aren't currently exported.
    """
    canonical = [
        "fold",
        "call",
        "open_2",
        "open_3",
        "open_4",
        "open_5",
        "all_in",
    ]
    if count <= 0:
        return canonical
    if count <= len(canonical):
        return canonical[:count]
    # Pad with raise_N placeholders.
    extras = [f"raise_{i}" for i in range(count - len(canonical))]
    return canonical + extras


# --------------------------------------------------------------------------- #
# Pure projection: raw average_strategy -> by_line
# --------------------------------------------------------------------------- #


def project_by_line(
    average_strategy: dict[str, Any] | None, *, class169: bool = False
) -> dict[str, dict[str, dict[str, float]]]:
    """Project a raw ``average_strategy`` mapping into a per-LINE summary.

    Keeps EVERY action line the engine produced. Returns a nested mapping::

        { history_str -> { hand_class -> { action_label -> prob } } }

    where ``history_str`` is the action-line suffix from the Rust infoset key
    (``"||p|"`` is the root / SB open; deeper lines append action tokens, e.g.
    ``"||p|b200"`` for the BB's response after an open, a 3-bet node, etc.).
    Within a line, probabilities are averaged across the concrete combos that
    map to the same hand class.

    ``class169`` selects the key parser:
      * ``False`` (default): ``"{hole_str}||p|<history>"`` — the 4-char
        hole_str is mapped to its 169 class and combos are averaged.
      * ``True``: ``"{class_label}||p|<history>"`` — the prefix IS already the
        class label; there is exactly one entry per (class, line) so the
        per-class "average" is the entry itself.

    PURE: ``average_strategy`` is read-only; the returned table is freshly
    built and shares no mutable state with the input.
    """
    if not average_strategy:
        return {}
    # history -> class -> (running sum of prob vectors, count)
    by_line: dict[str, dict[str, tuple[list[float], int]]] = {}
    for key, probs in average_strategy.items():
        if not probs:
            continue
        if class169:
            cls, hist = _split_class169_key(str(key))
        else:
            hole_str, hist = _split_preflop_key(str(key))
            cls = (
                _hand_class_from_hole_str(hole_str)
                if hole_str is not None
                else None
            )
        if cls is None:
            continue
        line_slot = by_line.setdefault(hist, {})
        prev = line_slot.get(cls)
        vec = [float(p) for p in probs]
        if prev is None:
            line_slot[cls] = (vec, 1)
        else:
            acc, cnt = prev
            if len(acc) == len(vec):
                line_slot[cls] = ([a + b for a, b in zip(acc, vec)], cnt + 1)
            # else: ragged action counts within a class — keep the first.

    out: dict[str, dict[str, dict[str, float]]] = {}
    for hist, class_map in by_line.items():
        line_out: dict[str, dict[str, float]] = {}
        for cls, (acc, cnt) in class_map.items():
            n = len(acc)
            if n == 0 or cnt == 0:
                continue
            labels = _action_labels_for_count(n)
            line_out[cls] = {labels[i]: acc[i] / cnt for i in range(n)}
        if line_out:
            out[hist] = line_out
    return out


# --------------------------------------------------------------------------- #
# Preflop line (node) token grammar
# --------------------------------------------------------------------------- #
#
# The engine emits strategy keys shaped ``"{hole_str}||p|<tokens>"``; the
# ``by_line`` keys are the ``"||p|<tokens>"`` history suffix per reachable
# node. Token grammar (verified empirically against
# ``_rust.solve_hunl_preflop_rvr``):
#
#   ``||p|``                 root — SB's first decision
#   ``c``                    SB limps (call)
#   ``b<amt>``               a bet/open to <amt> (amt = BB * 100)
#   ``r<amt>``               a raise/re-raise to <amt>
#   ``A``                    facing an all-in (next actor folds/calls)

_LINE_TOKEN_RE = re.compile(r"c|b\d+|r\d+|A")


def _line_body(suffix: str | None) -> str:
    """Strip the constant root marker (``||p|`` or normalized ``|p|``).

    Returns the post-marker token body (possibly empty for the root).
    """
    if suffix is None:
        return ""
    body = suffix
    if body.startswith("||p|"):
        body = body[len("||p|") :]
    elif body.startswith("|p|"):  # defensive: tolerate a normalized variant
        body = body[len("|p|") :]
    return body


def preflop_line_actor(suffix: str | None) -> str:
    """Return which player ACTS at node ``suffix`` — ``"SB"`` or ``"BB"``.

    Decodes the post-``||p|`` token body (``c``/``b<amt>``/``r<amt>``/``A``)
    and applies the engine's turn rule: the root (no tokens) is the SB's first
    decision, and play alternates with each token, so an EVEN token count means
    the SB acts and an ODD count means the BB acts. ``None`` / the bare root /
    an undecodable suffix all map to ``"SB"`` (the root actor).

    Engine-confirmed: the preflop root has ``cur_player == 0`` (SB).
    """
    body = _line_body(suffix)
    if body == "":
        return "SB"
    tokens = _LINE_TOKEN_RE.findall(body)
    # Undecodable grammar -> treat as the root actor so the badge still renders.
    if "".join(tokens) != body:
        return "SB"
    return "SB" if len(tokens) % 2 == 0 else "BB"


# --------------------------------------------------------------------------- #
# Off-path detection thresholds + labels
# --------------------------------------------------------------------------- #

# Threshold (fraction of total reach mass) below which a hand class is treated
# as "off-path" / not-in-range at the displayed node. 0.5% — at a 4-bet node
# folded-out hands carry reach ≈ 0 (orders of magnitude below this) while
# genuine 3-bet hands sit well above it.
_OFF_PATH_REACH_FRACTION: float = 0.005

# Fold-probability threshold above which a hand class is treated as
# fold-dominant at one of the displayed player's ancestor decision nodes.
# Once a hand folds ~100% at a node, every deeper action on this line is
# off-path regardless of how the normalized reach lands at a sparse deep node
# — this complements the pure reach threshold for fold-dominant hands it can
# miss (e.g. a node where only a handful of classes survive can inflate the
# survivors' normalized share). The continuing-action probabilities the reach
# walk multiplies in are the NON-fold actions, so we read the FOLD mass here.
_FOLD_DOMINANT_THRESHOLD: float = 0.99

# All-in-probability threshold above which a hand class is treated as
# all-in-dominant at one of the displayed player's ancestor decision nodes.
# Once a hand goes all-in ~100% at a node there is NO further voluntary action,
# so every deeper line is off-path — it carries over exactly like fold-dominance
# (the actor cannot act again after committing the stack). Mirrors
# ``_FOLD_DOMINANT_THRESHOLD``. The all-in mass is read from the EXACT all-in
# label (``_ALL_IN_LABEL``); it is NEVER summed into the bet/raise aggregation
# (``_bet_labels`` excludes ``all_in`` — see ``_bet_labels``).
_ALL_IN_DOMINANT_THRESHOLD: float = 0.99

# The engine's fold-action label in the per-class node-strategy maps. Verified
# against the source-of-truth ``_action_labels_for_count`` (which the
# projection uses to build ``by_line``): "fold" is canonically label index 0
# for every node. Pinned as a constant so a future relabel is a one-line
# change.
_FOLD_LABEL: str = "fold"

# The engine's all-in / call action labels in the per-class node-strategy maps
# (canonical labels from ``_action_labels_for_count``). Pinned as constants so a
# future relabel is a one-line change. ``_ALL_IN_LABEL`` is deliberately NOT in
# ``_bet_labels`` (which only returns ``open_*`` / ``raise_*``), so all-in mass
# is never folded into the bet/raise aggregation. ``_CALL_LABEL`` is retained
# for :func:`_label_for_token` (mapping the ``c`` history token), but a
# call/limp is NO LONGER a suppressing block under the SHOW-RESIDUAL policy: a
# hand that called/limped/checked to reach a deeper node made a NON-TERMINAL
# deviation and keeps its (dimmed) residual there.
_ALL_IN_LABEL: str = "all_in"
_CALL_LABEL: str = "call"

# Classification reason codes returned by :func:`mark_off_path_with_reason`
# (``None`` == on-path, full strategy shown normally). Under the SHOW-RESIDUAL
# policy ONLY the two TERMINAL codes suppress the strategy:
#
#   * :data:`REASON_FOLDED`  — fold-dominant at an ancestor (out of the hand).
#   * :data:`REASON_ALL_IN`  — all-in-dominant at an ancestor (committed).
#
# The non-terminal code KEEPS the residual (the UI dims it):
#
#   * :data:`REASON_DEVIATION_LOW_CONF` — a non-terminal deviation
#     (called/limped/checked/raised-a-different-size) whose normalized reach is
#     below :data:`_OFF_PATH_REACH_FRACTION`. The real strategy is preserved;
#     ``low_confidence=True`` flags the dim.
#
# Priority when several could apply across the ancestor walk:
# folded > all_in > deviation_low_conf.
REASON_FOLDED: str = "folded"
REASON_ALL_IN: str = "all_in"
REASON_DEVIATION_LOW_CONF: str = "deviation_low_conf"


def _bet_labels(node_strat: dict[str, dict[str, float]]) -> list[str]:
    """Return a node's bet/raise action labels in menu order.

    The engine reuses the same menu-position labels (``open_2 … open_5``,
    plus any ``raise_N`` placeholders) for opens AND re-raises. Fold / call /
    all_in are excluded — those are mapped from their own tokens. Order is the
    insertion order of the per-class action dict, which is the canonical menu
    order from :func:`_action_labels_for_count`.
    """
    if not node_strat:
        return []
    sample = next(iter(node_strat.values()))
    return [lbl for lbl in sample if lbl.startswith(("open_", "raise_"))]


def _sibling_bet_tokens(
    by_line: dict[str, dict[str, dict[str, float]]], prefix: str
) -> list[str]:
    """Return the bet/raise child tokens one ply below ``prefix``, sorted by size.

    e.g. for ``prefix == "||p|b200"`` this returns ``["r400", "r500", "r600",
    "r700"]`` (the BB's re-raise sizes). Sorted ascending by the embedded
    amount so the k-th sibling lines up with the k-th bet/raise label — the
    menu labels are also size-ordered, so rank-matching is size-matching.
    """
    body = _line_body(prefix)
    plen = len(_LINE_TOKEN_RE.findall(body))
    sibs: set[str] = set()
    for line in by_line:
        toks = _LINE_TOKEN_RE.findall(_line_body(line))
        if (
            len(toks) == plen + 1
            and "".join(toks[:plen]) == body
            and toks[plen]
            and toks[plen][0] in "br"
        ):
            sibs.add(toks[plen])
    return sorted(sibs, key=lambda t: int(t[1:]))


def _label_for_token(
    by_line: dict[str, dict[str, dict[str, float]]],
    prefix: str,
    token: str,
    node_strat: dict[str, dict[str, float]],
) -> str | None:
    """Map a history token to the continuing-action label at ``prefix``.

    * ``c`` -> ``"call"`` (limp / flat / check — the engine's call label)
    * ``A`` -> ``"all_in"``
    * ``b<amt>`` / ``r<amt>`` -> the bet/raise label at the token's RANK among
      its same-node siblings. The engine emits menu-position labels
      (``open_2 … open_5``), NOT amount-suffixed ones, so we match by size rank:
      the smallest sibling bet maps to the first bet label, etc. (verified
      against the live ``solve_hunl_preflop_rvr`` binding).

    Returns ``None`` when the token can't be resolved (unknown grammar / the
    sibling set is missing) so the reach walk FAILs SAFE.
    """
    if token == "c":
        return "call"
    if token == "A":
        return "all_in"
    sibs = _sibling_bet_tokens(by_line, prefix)
    labels = _bet_labels(node_strat)
    if token in sibs:
        k = sibs.index(token)
        if k < len(labels):
            return labels[k]
    return None


def _is_bet_token(token: str) -> bool:
    """``True`` for a bet/open/raise history token (``b<amt>`` / ``r<amt>``)."""
    return bool(token) and token[0] in "br"


def reach_and_reason(
    by_line: dict[str, dict[str, dict[str, float]]] | None,
    hand: str,
    target_hist: str | None,
) -> tuple[float, str | None] | None:
    """Walk the displayed player's line once; return ``(reach, block_reason)``.

    Single pass over the DISPLAYED player's own ancestor decision nodes on this
    line (the same walk :func:`reach` does). Returns a tuple:

      * ``reach`` — the product of this player's continuing-action probabilities
        (root / no gating nodes -> ``1.0``). This is the EXISTING reach signal.
        SIZE-AGNOSTIC at the player's OWN raise nodes: when the continuing token
        is a bet/raise (``b…``/``r…``) we credit the hand's TOTAL aggression mass
        (summed over EVERY bet/raise label at that node), NOT just the single
        matched-size label — a hand that raised by ANY size took this aggressive
        action and is in this branch. Call/limp (``c``) and all-in (``A``) stay
        exact (single, unambiguous actions). This fixes pure-size-mixers (e.g.
        AA at ``b300r700r1500`` 3-bets ~98% but almost purely to ``r900``, so the
        single-``r700`` reading was ~0 and falsely flagged it off-path).
      * ``block_reason`` — the reason code of the EARLIEST ancestor decision node
        of this player on the line that TERMINALLY removes the hand from the
        deeper line, or ``None`` when no single ancestor terminally blocks. Under
        the SHOW-RESIDUAL policy ONLY two literal-dominance codes block (per-node
        priority fold > all_in):

          - :data:`REASON_FOLDED` — fold prob ≥ :data:`_FOLD_DOMINANT_THRESHOLD`.
            Once a hand folds ~100% at a node it is OUT OF THE HAND, so every
            deeper action is suppressed.
          - :data:`REASON_ALL_IN` — all-in prob ≥
            :data:`_ALL_IN_DOMINANT_THRESHOLD`. After going all-in there is NO
            further voluntary action, so the hand is committed/out of decisions.
            The all-in mass is read from the EXACT :data:`_ALL_IN_LABEL` — it is
            NEVER summed into the bet/raise aggregation below (``_bet_labels``
            excludes ``all_in``).

        A call/limp/check is NOT a block: a hand that flat-called or checked to
        reach a deeper node made a NON-TERMINAL deviation. Its arriving range
        differs from the main line, so the solver's residual there is genuinely
        informative and is KEPT (dimmed when reach is low) rather than
        overwritten. (This REVERSES the prior ``called_closed`` suppression — the
        A3o/K3s case now SHOWS its dimmed residual on the 4-bet line.)

    Returns ``None`` (FAIL-SAFE) when the walk can't be fully computed —
    ``by_line`` is missing, a prior node along the line isn't present, the hand
    class is absent at a gating node, or a token can't be mapped to a label.
    Callers must NOT mark anything off-path for a line when this is ``None`` for
    any class. A missing dominance label at a node does NOT trip the fail-safe
    and does NOT mark a block (same posture as a missing continuing label that
    contributes 0.0): we only set a block on an affirmative ≥ threshold reading.
    """
    if by_line is None:
        return None
    toks = _LINE_TOKEN_RE.findall(_line_body(target_hist))
    actor = preflop_line_actor(target_hist)
    r = 1.0
    block_reason: str | None = None
    for i, tok in enumerate(toks):
        prefix = "||p|" + "".join(toks[:i])
        # Only the displayed player's OWN decisions gate their reach.
        if preflop_line_actor(prefix) != actor:
            continue
        node = by_line.get(prefix)
        if node is None or hand not in node:
            return None  # FAIL-SAFE: can't compute -> don't mark
        node_strat = node[hand]
        # TERMINAL-dominance checks. ``block_reason`` records the EARLIEST
        # blocking ancestor only (the ``is None`` guard freezes the first hit);
        # per-node priority is fold > all_in. We do NOT ``break`` — the reach
        # product below keeps its EXACT historical semantics (a fold-/all-in-
        # dominant hand multiplies in ~0 at this node on a continuation token, so
        # ``reach`` lands at ~0 just as before), and the deeper own-nodes still
        # exist in ``by_line`` (other hands reach them). A missing dominance label
        # -> 0.0 (no block), matching the missing-continuing-label posture.
        #
        # NOTE (SHOW-RESIDUAL): a call/limp/check is intentionally NOT a block.
        # A hand that flat-called or checked to reach a deeper node made a
        # NON-TERMINAL deviation; its residual there is genuinely informative and
        # is preserved (the old ``called_closed`` suppression is removed).
        if block_reason is None:
            # Fold: a ≥99% fold takes the hand OUT OF THE HAND downstream.
            if node_strat.get(_FOLD_LABEL, 0.0) >= _FOLD_DOMINANT_THRESHOLD:
                block_reason = REASON_FOLDED
            # All-in: committed — no further voluntary action after going all-in.
            # Read the EXACT all-in label (never the bet aggregate).
            elif node_strat.get(_ALL_IN_LABEL, 0.0) >= _ALL_IN_DOMINANT_THRESHOLD:
                block_reason = REASON_ALL_IN
        label = _label_for_token(by_line, prefix, tok, node)
        if label is None:
            return None
        # SIZE-AGNOSTIC reach crediting. The blueprint's raise nodes offer
        # MULTIPLE sizes (e.g. at ``||p|b300`` the BB's 3-bet menu is
        # ``r600``/``r700``/``r900``). The continuing token records the size the
        # CHART LINE took (``r700`` on ``b300r700r1500``), but the hand may put
        # almost all of its aggression on a DIFFERENT size of the same action
        # (AA 3-bets ~98% but almost purely to ``r900``, P(r700)≈0.006). The
        # size siblings are NOT mutually-exclusive paths for the off-path
        # question — a hand that raised by ANY size took this aggressive action
        # and is in this branch; only genuine folds/limps (never raised) are
        # off-path. So when the continuing action is a bet/raise we credit the
        # hand's TOTAL aggression mass (sum over EVERY bet/raise label at this
        # node), not just the single matched-size label. Call/limp (``c``) and
        # all-in (``A``) stay exact — they are single, unambiguous actions.
        # NOTE: the forthcoming postflop off-path module MUST apply the same
        # principle — postflop bets/raises are likewise offered at multiple
        # sizes, so reach must sum over all bet/raise labels, never one size.
        if _is_bet_token(tok):
            bet_labels = _bet_labels(node)
            r *= sum(node_strat.get(lbl, 0.0) for lbl in bet_labels)
        else:
            r *= node_strat.get(label, 0.0)
    return r, block_reason


def reach_and_fold_dominant(
    by_line: dict[str, dict[str, dict[str, float]]] | None,
    hand: str,
    target_hist: str | None,
) -> tuple[float, bool] | None:
    """Walk the line; return ``(reach, terminal_block)``.

    Backward-compatible thin wrapper over :func:`reach_and_reason`. The boolean
    is ``True`` when the hand is TERMINALLY blocked at some ancestor (fold- or
    all-in-dominant — the two suppressing reasons). The name (and its historical
    ``fold_dominant`` semantics) is retained so existing call sites + re-exports
    stay green; the all-in block flips the boolean ``True`` too. A call/limp is
    NO LONGER a block under the SHOW-RESIDUAL policy.

    Returns ``None`` (FAIL-SAFE) when the walk can't be fully computed.
    """
    rr = reach_and_reason(by_line, hand, target_hist)
    if rr is None:
        return None
    r, block_reason = rr
    return r, (block_reason is not None)


def reach(
    by_line: dict[str, dict[str, dict[str, float]]] | None,
    hand: str,
    target_hist: str | None,
) -> float | None:
    """Compute a hand class's reach probability at node ``target_hist``.

    Walks the action line token-by-token, multiplying in only the DISPLAYED
    player's own continuing-action probabilities (the opponent's decisions
    don't gate this player's reach to one of *their own* nodes). The root
    (no tokens) has reach 1.0 for every class — uniform, so nothing is marked.

    ``by_line`` is the ``{ line -> { hand_class -> { label -> prob } } }`` map.
    Returns ``None`` (FAIL-SAFE) when reach can't be fully computed — ``by_line``
    is missing, a prior node along the line isn't present, the hand class is
    absent at a gating node, or a token can't be mapped to a label. Callers must
    NOT mark anything off-path for a line when reach is ``None`` for any class.

    Thin wrapper over :func:`reach_and_fold_dominant` that drops the
    fold-dominant flag, preserving the historical ``float | None`` contract.
    """
    rfd = reach_and_fold_dominant(by_line, hand, target_hist)
    if rfd is None:
        return None
    return rfd[0]


# --------------------------------------------------------------------------- #
# Public primitives: mark + clean
# --------------------------------------------------------------------------- #


def mark_off_path_with_reason(
    by_line: dict[str, dict[str, dict[str, float]]] | None,
    line: str | None,
    hand_classes: list[str] | None = None,
) -> dict[str, str | None]:
    """Return ``{hand_class -> reason}`` for a single ``line`` in ``by_line``.

    SHOW-RESIDUAL taxonomy. ``reason`` is one of:

      * ``None`` — ON-PATH (full reach / healthy deviation): show the strategy
        normally.
      * :data:`REASON_FOLDED` — fold-dominant at an ancestor: OUT OF THE HAND,
        SUPPRESS the strategy (grey, no letters). Terminal.
      * :data:`REASON_ALL_IN` — all-in-dominant at an ancestor: committed,
        SUPPRESS the strategy. Terminal.
      * :data:`REASON_DEVIATION_LOW_CONF` — a NON-TERMINAL deviation
        (called/limped/checked/raised-a-different-size to reach here) whose
        normalized reach is below :data:`_OFF_PATH_REACH_FRACTION`. The real
        residual is KEPT (NOT suppressed); the UI DIMS it. See
        :func:`low_confidence_signal`.

    ONLY the two terminal codes (folded / all_in) suppress the strategy. A
    call/limp/check/size-deviation is NOT terminal — its arriving range differs
    from the main line, so the solver's residual is genuinely informative and is
    preserved. A genuinely-low-reach such deviation is flagged
    ``deviation_low_conf`` so the UI dims it, but the strategy is NEVER
    overwritten. (This REVERSES the prior ``called_closed`` suppression — A3o /
    K3s that flat-called the open now SHOW their dimmed residual at the 4-bet
    node.)

    Per-class priority: ``folded > all_in > deviation_low_conf`` (a terminal
    block outranks the low-reach flag).

    Both signals come from a SINGLE walk per class via :func:`reach_and_reason`.
    FAIL-SAFE: if that walk is ``None`` for ANY class (a prior node missing, e.g.
    a partial live snapshot), nothing is classified — every class returns
    ``None``. The root node has no gating nodes -> uniform reach + no dominance,
    so nothing is classified there.

    ``hand_classes`` defaults to the classes present at ``line`` in ``by_line``
    (or the empty set when the line / map is absent).
    """
    if hand_classes is None:
        node = (by_line or {}).get(line or "", {})
        hand_classes = list(node.keys())
    reaches: dict[str, float] = {}
    block_reason: dict[str, str | None] = {}
    for cls in hand_classes:
        rr = reach_and_reason(by_line, cls, line)
        if rr is None:
            # Walk not fully computable for this line -> classify nothing.
            return {cls: None for cls in hand_classes}
        reaches[cls], block_reason[cls] = rr
    # Normalize reach over the NON-TERMINALLY-blocked classes only. A blocked
    # (folded / all-in) hand's walk short-circuits at the blocking ancestor, so
    # its ``reach`` is the pre-block product (often 1.0) — a meaningless artifact
    # that must NOT inflate the denominator and drag genuine reachers below the
    # threshold. (Pre-block hands that genuinely never reached carry reach 0 and
    # are already excluded from the mass by value. A low-reach DEVIATION is NOT
    # blocked, so its tiny reach IS in the total — exactly what we want, since it
    # is a real arrival, just a rare one.)
    total = sum(
        reaches[cls]
        for cls in hand_classes
        if block_reason[cls] is None
    )

    def _reason_for(cls: str) -> str | None:
        # A terminal block (folded / all_in) wins outright — strategy suppressed.
        if block_reason[cls] is not None:
            return block_reason[cls]
        if total <= 0.0:
            # Degenerate (all-zero) reach: can't discriminate -> show normally.
            return None
        # Non-terminal deviation with a genuinely low arrival rate -> KEEP the
        # residual but flag it low-confidence so the UI dims it.
        if (reaches[cls] / total) < _OFF_PATH_REACH_FRACTION:
            return REASON_DEVIATION_LOW_CONF
        return None

    return {cls: _reason_for(cls) for cls in hand_classes}


def low_confidence_signal(
    by_line: dict[str, dict[str, dict[str, float]]] | None,
    line: str | None,
    hand_classes: list[str] | None = None,
) -> dict[str, bool]:
    """Return ``{hand_class -> low_confidence}`` for a single ``line``.

    Parallel dim signal to :func:`mark_off_path_with_reason`: ``True`` exactly
    for the classes whose reason is :data:`REASON_DEVIATION_LOW_CONF` (a shown
    residual that is rarely reached on this line, so the UI dims it). The
    genuinely-out (folded / all_in) classes are SUPPRESSED, not dimmed, so they
    are ``False`` here; on-path classes are ``False`` too.

    FAIL-SAFE: when the walk isn't computable for any class, everything is
    ``False``.
    """
    reasons = mark_off_path_with_reason(by_line, line, hand_classes)
    return {
        cls: reason == REASON_DEVIATION_LOW_CONF for cls, reason in reasons.items()
    }


def mark_off_path(
    by_line: dict[str, dict[str, dict[str, float]]] | None,
    line: str | None,
    hand_classes: list[str] | None = None,
) -> dict[str, bool]:
    """Return ``{hand_class -> suppress}`` for a single ``line`` in ``by_line``.

    Under the SHOW-RESIDUAL policy ``True`` means SUPPRESS the strategy, and it
    is ``True`` ONLY for the TERMINAL classes (fold-dominant or all-in-dominant
    at an ancestor — the hand is out of the hand / committed). A low-reach
    NON-TERMINAL deviation (:data:`REASON_DEVIATION_LOW_CONF`) is ``False``
    (its residual is SHOWN, just dimmed — see :func:`low_confidence_signal`), and
    on-path classes are ``False``.

    Derived from :func:`mark_off_path_with_reason` so the boolean and the reason
    map stay consistent (``suppress == reason in {folded, all_in}``). FAIL-SAFE:
    when the walk isn't fully computable for any class, nothing is suppressed.
    The root node has no gating nodes -> nothing is suppressed there.

    ``hand_classes`` defaults to the classes present at ``line`` in ``by_line``
    (or the empty set when the line / map is absent).
    """
    reasons = mark_off_path_with_reason(by_line, line, hand_classes)
    return {
        cls: reason in (REASON_FOLDED, REASON_ALL_IN)
        for cls, reason in reasons.items()
    }


def _fold_overwrite(node_strat: dict[str, float]) -> dict[str, float]:
    """Return a fresh action dict folded 100% (fold=1.0, everything else 0.0).

    Preserves the node's action-label set so the cleaned table keeps the same
    schema; the fold label (:data:`_FOLD_LABEL`) is forced to 1.0 and is added
    if it was somehow absent.
    """
    cleaned = {label: 0.0 for label in node_strat}
    cleaned[_FOLD_LABEL] = 1.0
    return cleaned


def _all_in_overwrite(node_strat: dict[str, float]) -> dict[str, float]:
    """Return a fresh action dict committed all-in (all_in=1.0, else 0.0).

    Preserves the node's action-label set. The all-in label
    (:data:`_ALL_IN_LABEL`) is forced to 1.0 ONLY when it is already present in
    the node's schema — a node that offers no all-in action (e.g. the engine
    didn't emit it at this depth) cannot be made "1.0 all-in" without fabricating
    a label, so in that degenerate case we fall back to the fold overwrite (the
    committed hand has no real decision either way and must not show a residual).
    """
    if _ALL_IN_LABEL not in node_strat:
        return _fold_overwrite(node_strat)
    cleaned = {label: 0.0 for label in node_strat}
    cleaned[_ALL_IN_LABEL] = 1.0
    return cleaned


def clean_off_path(
    by_line: dict[str, dict[str, dict[str, float]]] | None,
    line: str | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Return a NEW deep-copied ``by_line`` cleaned under the SHOW-RESIDUAL policy.

    Per :func:`mark_off_path_with_reason`, ONLY the two TERMINAL classes are
    overwritten — the hands that genuinely have no decision on this line:

      * :data:`REASON_FOLDED`  -> fold(1.0) / everything-else 0.0 (it folded).
      * :data:`REASON_ALL_IN`  -> all-in(1.0) / everything-else 0.0 when the node
        carries an all-in label, else fold(1.0) (it committed the stack).

    EVERYTHING ELSE is copied through UNCHANGED — including non-terminal
    deviations and low-reach residuals (:data:`REASON_DEVIATION_LOW_CONF`). A
    programmatic consumer asking "what's the strategy" gets the solver's real
    residual for deviations (the arriving range differs off the main line, so the
    residual is informative), and a fixed fold/all-in ONLY for hands that
    literally folded / committed.

    * ``line=None`` -> clean EVERY line in ``by_line``, each node evaluated
      independently against its own reach walk.
    * ``line="..."`` -> clean ONLY that line (other lines are deep-copied
      through unchanged).

    NEVER mutates the input — the input ``by_line`` and every nested dict are
    left byte-for-byte intact; the result is a deep copy. ``None`` / empty input
    fails safe to ``{}``.
    """
    out = copy.deepcopy(by_line) if by_line else {}
    if not out:
        return out
    target_lines = list(out.keys()) if line is None else [line]
    for ln in target_lines:
        node = out.get(ln)
        if not node:
            continue
        reasons = mark_off_path_with_reason(out, ln, list(node.keys()))
        for cls, reason in reasons.items():
            if reason == REASON_FOLDED:
                node[cls] = _fold_overwrite(node[cls])
            elif reason == REASON_ALL_IN:
                node[cls] = _all_in_overwrite(node[cls])
            # REASON_DEVIATION_LOW_CONF / None -> KEEP the residual unchanged.
    return out


# --------------------------------------------------------------------------- #
# One-call programmatic API: raw average_strategy -> (cleaned) by_line
# --------------------------------------------------------------------------- #


def strategy_table(
    average_strategy: dict[str, Any] | None,
    *,
    clean: bool = True,
    class169: bool = False,
) -> dict[str, dict[str, dict[str, float]]]:
    """Project a raw ``average_strategy`` mapping into a per-line strategy table.

    ``average_strategy`` is the raw ``rust_out["average_strategy"]`` mapping
    (1326 or class169 kernel — select with ``class169``). Returns the
    ``{ line -> { hand_class -> { action_label -> prob } } }`` table.

    * ``clean=True`` (DEFAULT) -> follows :func:`clean_off_path`: ONLY the
      terminal hands are overwritten (folded -> fold(1.0), all-in -> all-in(1.0)
      when present); non-terminal deviations + low-reach residuals KEEP the
      solver's real strategy.
    * ``clean=False`` -> the raw projection, every node's residual intact.

    CRITICAL: the input ``average_strategy`` is NEVER mutated or cleaned.
    Cleaning happens only on the freshly-built returned table (a deep copy
    when ``clean=True``), so internal consumers (exploitability, blueprint
    generation, differential tests) keep reading the raw, unmodified
    strategy.
    """
    by_line = project_by_line(average_strategy, class169=class169)
    if not clean:
        return by_line
    return clean_off_path(by_line, line=None)
