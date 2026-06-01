"""Pure (GUI-free) tests for ``poker_solver.preflop_offpath``.

Covers the SHOW-RESIDUAL policy public entry points:
  * :func:`mark_off_path_with_reason` — the taxonomy (None / folded / all_in /
    deviation_low_conf).
  * :func:`mark_off_path` — SUPPRESS signal (True ONLY for folded / all_in).
  * :func:`low_confidence_signal` — the dim signal (True for deviation_low_conf).
  * :func:`clean_off_path` — overwrite ONLY folded->fold / all_in->all-in;
    PRESERVE the residual everywhere else, never mutating the input.
  * :func:`strategy_table` — the ``average_strategy`` -> ``by_line`` projection,
    cleaned by DEFAULT (following clean_off_path), with a raw opt-out, never
    mutating the raw source.

No nicegui / AppState import — this module is the GUI-agnostic contract.
"""

from __future__ import annotations

import copy

from poker_solver.preflop_offpath import (
    _ALL_IN_DOMINANT_THRESHOLD,
    _ALL_IN_LABEL,
    _FOLD_DOMINANT_THRESHOLD,
    _FOLD_LABEL,
    REASON_ALL_IN,
    REASON_DEVIATION_LOW_CONF,
    REASON_FOLDED,
    _bet_labels,
    clean_off_path,
    low_confidence_signal,
    mark_off_path,
    mark_off_path_with_reason,
    project_by_line,
    reach_and_fold_dominant,
    strategy_table,
)


def _all_169_classes() -> list[str]:
    from poker_solver.preflop_offpath import _ALL_169_HAND_CLASSES

    return sorted(_ALL_169_HAND_CLASSES)


def _synthetic_by_line() -> dict[str, dict[str, dict[str, float]]]:
    """A small fully-specified tree mirroring the real engine line shapes.

    The opener (SB) opens to 2bb; the BB either 3-bets (``r400`` … ``r700``)
    or flat-calls. Only the genuine 3-bet hands (AA/KK/QJo) put real reach onto
    the 4-bet node ``||p|b200r400r1000``; the flat-call hands (72o) reach it at
    ~0 (a low-confidence NON-TERMINAL deviation — they CALLED, they did not
    fold). 82s instead FOLDS ≥99% at its own gating node so it is genuinely OUT
    OF THE HAND (terminal -> suppressed).
    """
    classes = _all_169_classes()
    raisers = {"AA", "KK", "QJo"}

    def node_b200(cls: str) -> dict[str, float]:
        if cls in raisers:
            return {
                "fold": 0.0,
                "call": 0.4,
                "open_2": 0.5,  # the 3-bet (r400) -> nonzero BB reach
                "open_3": 0.1,
                "open_4": 0.0,
                "open_5": 0.0,
                "all_in": 0.0,
            }
        if cls == "82s":
            # Fold-dominant at the BB node: TERMINAL -> suppressed (out of hand).
            return {
                "fold": 1.0,
                "call": 0.0,
                "open_2": 0.0,
                "open_3": 0.0,
                "open_4": 0.0,
                "open_5": 0.0,
                "all_in": 0.0,
            }
        return {
            "fold": 0.0,
            "call": 1.0,  # flat-calls the open -> low-conf deviation at the 4-bet
            "open_2": 0.0,
            "open_3": 0.0,
            "open_4": 0.0,
            "open_5": 0.0,
            "all_in": 0.0,
        }

    root = {
        c: {"fold": 0.0, "call": 0.2, "open_2": 0.5, "open_3": 0.3} for c in classes
    }
    return {
        "||p|": root,
        "||p|b200": {c: node_b200(c) for c in classes},
        # Sibling raise tokens (existence drives the rank->label mapping).
        "||p|b200r400": {c: {"fold": 0.0, "call": 1.0} for c in classes},
        "||p|b200r500": {c: {"fold": 0.0, "call": 1.0} for c in classes},
        "||p|b200r600": {c: {"fold": 0.0, "call": 1.0} for c in classes},
        "||p|b200r700": {c: {"fold": 0.0, "call": 1.0} for c in classes},
        # The 4-bet line we display (its own residual is what we PRESERVE).
        "||p|b200r400r1000": {
            c: {"fold": 0.0, "call": 0.99, "open_2": 0.01} for c in classes
        },
    }


# --------------------------------------------------------------------------- #
# mark_off_path (SUPPRESS) + low_confidence_signal (DIM)
# --------------------------------------------------------------------------- #


def test_suppress_only_terminal_folder() -> None:
    """At the 4-bet node only the genuine FOLDER (82s) is suppressed. A
    flat-caller (72o) made a NON-TERMINAL deviation -> NOT suppressed (its
    residual is shown, dimmed). The 3-bet hands are on-path."""
    by_line = _synthetic_by_line()
    line = "||p|b200r400r1000"
    classes = _all_169_classes()
    sup = mark_off_path(by_line, line, classes)
    lc = low_confidence_signal(by_line, line, classes)
    # 82s folded -> suppressed; NOT a dimmed residual.
    assert sup["82s"] is True
    assert lc["82s"] is False
    # 72o flat-called (non-terminal) -> NOT suppressed, shown dimmed.
    assert sup["72o"] is False
    assert lc["72o"] is True
    # Genuine 3-bet hands -> on-path (neither suppressed nor dimmed).
    for cls in ("AA", "KK", "QJo"):
        assert sup[cls] is False
        assert lc[cls] is False


def test_mark_off_path_root_uniform_nothing_flagged() -> None:
    """The root open node has uniform reach (1.0 for every class) and no
    fold-dominant ancestor, so NOTHING is suppressed or dimmed."""
    by_line = _synthetic_by_line()
    classes = _all_169_classes()
    sup = mark_off_path(by_line, "||p|", classes)
    lc = low_confidence_signal(by_line, "||p|", classes)
    assert not any(sup.values()), "root node must not suppress any class"
    assert not any(lc.values()), "root node must not dim any class"


def test_mark_off_path_default_hand_classes_from_node() -> None:
    """``hand_classes=None`` defaults to the classes present at the line."""
    by_line = _synthetic_by_line()
    sup = mark_off_path(by_line, "||p|b200r400r1000")
    assert set(sup) == set(_all_169_classes())
    assert sup["82s"] is True and sup["72o"] is False and sup["AA"] is False


def test_mark_off_path_failsafe_missing_prior_node() -> None:
    """FAIL-SAFE: when a prior gating node is missing from ``by_line`` (e.g. a
    partial snapshot), reach is incomputable, so NOTHING is suppressed/dimmed."""
    by_line = _synthetic_by_line()
    del by_line["||p|b200"]  # drop the BB's gating node
    classes = _all_169_classes()
    sup = mark_off_path(by_line, "||p|b200r400r1000", classes)
    lc = low_confidence_signal(by_line, "||p|b200r400r1000", classes)
    assert not any(sup.values()), "missing prior node must disable suppression"
    assert not any(lc.values()), "missing prior node must disable dimming"


def test_mark_off_path_failsafe_no_by_line() -> None:
    """FAIL-SAFE: a None / empty ``by_line`` suppresses nothing."""
    assert mark_off_path(None, "||p|", ["AA", "72o"]) == {"AA": False, "72o": False}
    assert mark_off_path({}, "||p|", ["AA", "72o"]) == {"AA": False, "72o": False}


# --------------------------------------------------------------------------- #
# clean_off_path — overwrite ONLY terminal; PRESERVE residual elsewhere
# --------------------------------------------------------------------------- #


def test_clean_off_path_overwrites_only_folder_preserves_residual() -> None:
    """Only the genuine FOLDER (82s) is overwritten to fold; the flat-caller
    (72o) and the on-path 3-bet hands KEEP their real residual unchanged."""
    by_line = _synthetic_by_line()
    line = "||p|b200r400r1000"
    cleaned = clean_off_path(by_line, line)
    node = cleaned[line]
    # 82s folded -> overwritten to fold(1.0).
    assert node["82s"][_FOLD_LABEL] == 1.0
    assert all(v == 0.0 for k, v in node["82s"].items() if k != _FOLD_LABEL)
    # 72o flat-called (non-terminal low-conf deviation) -> residual PRESERVED.
    assert node["72o"] == by_line[line]["72o"]
    assert node["72o"][_FOLD_LABEL] == 0.0
    # AA/KK/QJo on-path -> unchanged from the raw projection.
    for cls in ("AA", "KK", "QJo"):
        assert node[cls] == by_line[line][cls]


def test_clean_off_path_does_not_mutate_input() -> None:
    """``clean_off_path`` returns a deep copy; the input is byte-for-byte
    unchanged."""
    by_line = _synthetic_by_line()
    before = copy.deepcopy(by_line)
    _ = clean_off_path(by_line, "||p|b200r400r1000")
    assert by_line == before, "input by_line must not be mutated"
    # And the returned table is a distinct object (no shared nested dicts):
    # mutating the cleaned copy must not touch the raw input (whose 82s 4-bet
    # residual is the un-overwritten {fold:0, call:0.99, open_2:0.01}).
    cleaned = clean_off_path(by_line, "||p|b200r400r1000")
    cleaned["||p|b200r400r1000"]["82s"]["fold"] = -999.0
    assert by_line["||p|b200r400r1000"]["82s"]["fold"] == 0.0


def test_clean_off_path_none_input_failsafe() -> None:
    """``None`` / empty input fails safe to ``{}``."""
    assert clean_off_path(None) == {}
    assert clean_off_path({}) == {}


def test_clean_off_path_line_none_cleans_every_line() -> None:
    """``line=None`` cleans EVERY line; each node evaluated independently.

    The root stays fully intact (uniform reach -> nothing terminal); the deep
    4-bet node has ONLY its genuine folder (82s) overwritten while the
    flat-caller residual survives.
    """
    by_line = _synthetic_by_line()
    cleaned = clean_off_path(by_line, line=None)
    # Root: nothing terminal -> identical to raw.
    assert cleaned["||p|"] == by_line["||p|"]
    # Deep node: only the folder is overwritten; the flat-caller residual stays.
    deep = cleaned["||p|b200r400r1000"]
    assert deep["82s"][_FOLD_LABEL] == 1.0
    assert deep["72o"] == by_line["||p|b200r400r1000"]["72o"]
    assert deep["AA"] == by_line["||p|b200r400r1000"]["AA"]


def test_clean_off_path_single_line_leaves_others_raw() -> None:
    """``line="..."`` cleans only that line; other lines pass through unchanged
    (the deep node's folder is NOT overwritten when cleaning only the root)."""
    by_line = _synthetic_by_line()
    cleaned = clean_off_path(by_line, "||p|")
    # The deep node was not the target -> still raw.
    assert cleaned["||p|b200r400r1000"] == by_line["||p|b200r400r1000"]


def test_clean_off_path_all_in_overwrites_to_all_in() -> None:
    """An all-in-dominant terminal hand is overwritten to all-in(1.0) when the
    displayed node carries an all-in label (not to fold)."""
    by_line = {
        "||p|": {
            "SHOVER": {"fold": 0.0, "call": 0.0, "open_2": 0.0, "all_in": 1.0},
            "AGGRO": {"fold": 0.0, "call": 0.0, "open_2": 1.0, "all_in": 0.0},
        },
        "||p|b100": {
            "SHOVER": {"fold": 0.0, "call": 1.0},
            "AGGRO": {"fold": 0.0, "call": 1.0},
        },
        # 4-bet line we clean; carries an all_in label so all-in overwrite applies.
        "||p|b100r600": {
            "SHOVER": {"fold": 0.0, "call": 0.5, "open_2": 0.4, "all_in": 0.1},
            "AGGRO": {"fold": 0.0, "call": 0.5, "open_2": 0.4, "all_in": 0.1},
        },
    }
    line = "||p|b100r600"
    cleaned = clean_off_path(by_line, line)
    shover = cleaned[line]["SHOVER"]
    assert shover[_ALL_IN_LABEL] == 1.0
    assert all(v == 0.0 for k, v in shover.items() if k != _ALL_IN_LABEL)
    # AGGRO opened 100% at the root -> on-path -> residual preserved.
    assert cleaned[line]["AGGRO"] == by_line[line]["AGGRO"]


# --------------------------------------------------------------------------- #
# strategy_table — projection + default-clean / raw opt-out
# --------------------------------------------------------------------------- #


def _synthetic_average_strategy() -> dict[str, list[float]]:
    """A raw class169-kernel ``average_strategy`` mapping.

    Keys are ``"<class>||p|<history>"``; values are probability vectors in the
    canonical menu order ``[fold, call, open_2, open_3, ...]``. Mirrors the real
    binding shape so ``project_by_line(..., class169=True)`` reconstructs the
    same by_line the GUI builds.
    """
    classes = _all_169_classes()
    raisers = {"AA", "KK", "QJo"}
    out: dict[str, list[float]] = {}
    for c in classes:
        # root open
        out[f"{c}||p|"] = [0.0, 0.2, 0.5, 0.3]
        # BB response to a 2bb open
        if c in raisers:
            out[f"{c}||p|b200"] = [0.0, 0.4, 0.5, 0.1, 0.0, 0.0, 0.0]
        elif c == "82s":
            # genuine folder -> terminal
            out[f"{c}||p|b200"] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            # flat-caller -> non-terminal deviation
            out[f"{c}||p|b200"] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        # sibling raise tokens at the BB node (drive rank->label mapping)
        for amt in ("r400", "r500", "r600", "r700"):
            out[f"{c}||p|b200{amt}"] = [0.0, 1.0]
        # the displayed 4-bet node
        out[f"{c}||p|b200r400r1000"] = [0.0, 0.99, 0.01]
    return out


def test_strategy_table_default_clean_overwrites_only_folder() -> None:
    """``strategy_table`` defaults to ``clean=True`` -> only the genuine FOLDER
    (82s) is overwritten to fold at the 4-bet node; the flat-caller residual
    (72o) and the 3-bet hands keep their real strategy."""
    avg = _synthetic_average_strategy()
    table = strategy_table(avg, class169=True)  # clean defaults to True
    node = table["||p|b200r400r1000"]
    assert node["82s"][_FOLD_LABEL] == 1.0
    assert all(v == 0.0 for k, v in node["82s"].items() if k != _FOLD_LABEL)
    # 72o flat-called -> residual preserved.
    assert node["72o"]["call"] == 0.99
    assert node["72o"]["open_2"] == 0.01
    # Genuine 3-bet hands keep their real strategy.
    assert node["AA"]["call"] == 0.99
    assert node["AA"]["open_2"] == 0.01


def test_strategy_table_raw_keeps_residual_noise() -> None:
    """``clean=False`` returns the raw projection — every node's residual intact,
    including the genuine folder (NOT overwritten)."""
    avg = _synthetic_average_strategy()
    raw = strategy_table(avg, class169=True, clean=False)
    node = raw["||p|b200r400r1000"]
    # 82s carries its raw 4-bet residual, NOT folded (clean=False).
    assert node["82s"]["call"] == 0.99
    assert node["82s"]["open_2"] == 0.01
    assert node["82s"][_FOLD_LABEL] == 0.0


def test_strategy_table_default_diverges_from_raw_only_for_folder() -> None:
    """Default-clean and raw differ ONLY at the genuine terminal folder; the
    flat-caller residual + on-path entries match exactly."""
    avg = _synthetic_average_strategy()
    cleaned = strategy_table(avg, class169=True)
    raw = strategy_table(avg, class169=True, clean=False)
    deep = "||p|b200r400r1000"
    assert cleaned[deep]["82s"] != raw[deep]["82s"]  # folder overwritten
    assert cleaned[deep]["72o"] == raw[deep]["72o"]  # flat-caller residual kept
    assert cleaned[deep]["AA"] == raw[deep]["AA"]  # on-path identical
    # Root is uniform -> identical in both.
    assert cleaned["||p|"] == raw["||p|"]


def test_strategy_table_does_not_mutate_average_strategy() -> None:
    """CRITICAL: the raw ``average_strategy`` source is NEVER mutated/cleaned by
    ``strategy_table`` (internal consumers keep reading the source of truth)."""
    avg = _synthetic_average_strategy()
    before = copy.deepcopy(avg)
    _ = strategy_table(avg, class169=True)  # default clean
    assert avg == before, "default-clean must not touch average_strategy"
    _ = strategy_table(avg, class169=True, clean=False)  # raw
    assert avg == before, "raw projection must not touch average_strategy"


def test_strategy_table_matches_project_by_line_when_raw() -> None:
    """``strategy_table(clean=False)`` is exactly the pure projection."""
    avg = _synthetic_average_strategy()
    assert strategy_table(avg, class169=True, clean=False) == project_by_line(
        avg, class169=True
    )


def test_strategy_table_1326_kernel_keys() -> None:
    """The default (1326) kernel parses ``"{hole_str}||p|<hist>"`` keys and
    aggregates combos to 169 classes."""
    # AsAh + AdAc are both the AA class; average should reconstruct AA's root.
    avg = {
        "AsAh||p|": [0.0, 0.1, 0.9],
        "AdAc||p|": [0.0, 0.3, 0.7],
    }
    raw = strategy_table(avg, clean=False)  # class169=False default
    assert "AA" in raw["||p|"]
    aa = raw["||p|"]["AA"]
    # Mean of the two combos: call = (0.1+0.3)/2 = 0.2, open_2 = (0.9+0.7)/2 = 0.8
    assert abs(aa["call"] - 0.2) < 1e-9
    assert abs(aa["open_2"] - 0.8) < 1e-9


# --------------------------------------------------------------------------- #
# Size-agnostic reach at the actor's OWN raise nodes (synthetic)
# --------------------------------------------------------------------------- #
#
# The blueprint's raise nodes offer MULTIPLE sizes; a hand that made an
# aggressive action of ANY size IS in the raise branch. The reach walk must
# therefore credit a bet/raise continuing token with the hand's TOTAL
# aggression mass (sum over every bet/raise label), NOT just the single
# matched-size label. This is the AA fix and must NOT regress.


def _size_mixer_by_line() -> dict[str, dict[str, dict[str, float]]]:
    """A node whose continuing token is the SMALL raise size, while the in-range
    hand puts ALL its raise mass on the BIG size.

    Line: SB opens ``b300``; BB 3-bets; the displayed line takes the BB's SMALL
    3-bet token ``r600``. ``BIG`` 3-bets ~98% but almost purely to the BIG size
    (``r900``), with P(r600) ≈ 0.005 — the exact pure-size-mixer shape. ``FLAT``
    only ever calls (never raises -> non-terminal low-conf deviation) and
    ``FOLDER`` folds 100% (terminal -> suppressed).
    """
    # Menu labels at the BB node, in size order (engine reuses open_* labels).
    def bb_node(kind: str) -> dict[str, float]:
        if kind == "BIG":
            # ~98% 3-bet, almost all on the BIG size; tiny mass on the small one.
            return {
                "fold": 0.02,
                "call": 0.0,
                "open_2": 0.005,  # the SMALL 3-bet size (r600) -> matched token
                "open_3": 0.975,  # the BIG 3-bet size (r900) -> where the mass is
            }
        if kind == "FLAT":
            return {"fold": 0.0, "call": 1.0, "open_2": 0.0, "open_3": 0.0}
        # FOLDER
        return {"fold": 1.0, "call": 0.0, "open_2": 0.0, "open_3": 0.0}

    classes = ("BIG", "FLAT", "FOLDER")
    return {
        "||p|": {c: {"fold": 0.0, "call": 0.2, "open_2": 0.8} for c in classes},
        "||p|b300": {c: bb_node(c) for c in classes},
        # Sibling raise tokens at the BB node: r600 (small) and r900 (big). Their
        # existence drives the rank->label mapping (r600 -> open_2, r900 ->
        # open_3) used by the off-path walk.
        "||p|b300r600": {c: {"fold": 0.0, "call": 1.0} for c in classes},
        "||p|b300r900": {c: {"fold": 0.0, "call": 1.0} for c in classes},
        # The displayed line takes the SMALL 3-bet (r600) then SB 4-bets to r1500.
        "||p|b300r600r1500": {
            c: {"fold": 0.0, "call": 0.9, "open_2": 0.1} for c in classes
        },
    }


def test_size_agnostic_reach_credits_total_aggression_mass() -> None:
    """A hand that puts ALL its raise mass on the BIG size is ON-PATH on the
    SMALL-size line — the reach walk credits its TOTAL aggression mass, not the
    single matched-size (small) label whose prob is ~0. (AA fix regression.)"""
    by_line = _size_mixer_by_line()
    line = "||p|b300r600r1500"
    sup = mark_off_path(by_line, line, ["BIG", "FLAT", "FOLDER"])
    lc = low_confidence_signal(by_line, line, ["BIG", "FLAT", "FOLDER"])
    # BIG took an aggressive action (of a DIFFERENT size) -> on-path, full reach.
    assert sup["BIG"] is False and lc["BIG"] is False
    # FLAT only ever called -> NON-TERMINAL deviation: NOT suppressed, dimmed.
    assert sup["FLAT"] is False and lc["FLAT"] is True
    # FOLDER folded 100% -> terminal -> suppressed.
    assert sup["FOLDER"] is True and lc["FOLDER"] is False


def test_size_agnostic_reach_value_is_total_raise_mass() -> None:
    """The reach value at a bet/raise token is the SUM over all bet/raise labels
    (total aggression), so BIG's reach equals 0.005 + 0.975, NOT 0.005."""
    from poker_solver.preflop_offpath import reach

    by_line = _size_mixer_by_line()
    line = "||p|b300r600r1500"
    r_big = reach(by_line, "BIG", line)
    assert r_big is not None
    assert abs(r_big - (0.005 + 0.975)) < 1e-9, r_big
    # A pure flat-caller never raised -> zero aggression mass credited.
    assert reach(by_line, "FLAT", line) == 0.0


def test_size_agnostic_call_token_stays_exact() -> None:
    """A CALL/limp continuing token still credits the EXACT call prob (the
    size-agnostic summing applies ONLY to bet/raise tokens)."""
    from poker_solver.preflop_offpath import reach

    by_line = {
        "||p|": {"AA": {"fold": 0.0, "call": 0.3, "open_2": 0.7}},
        "||p|c": {"AA": {"fold": 0.0, "call": 1.0}},
        "||p|cc": {"AA": {"fold": 0.0, "call": 1.0}},
    }
    assert reach(by_line, "AA", "||p|cc") == 0.3


# --------------------------------------------------------------------------- #
# REGRESSION: the AA fix against the REAL shipped blueprint (must NOT regress)
# --------------------------------------------------------------------------- #


def _real_blueprint_by_line() -> dict[str, dict[str, dict[str, float]]] | None:
    """Load the 100BB / anteNone blueprint via the SAME path the GUI uses
    (``BlueprintRouter.extract_all_lines``). Returns ``None`` when the shipped
    bundle is not on disk in this checkout."""
    try:
        from ui.blueprint_router import BlueprintRouter, default_asset_dir
    except Exception:  # noqa: BLE001
        return None
    router = BlueprintRouter.from_asset_dir(default_asset_dir())
    if router is None:
        return None
    by_line = router.extract_all_lines(stack_bb=100, ante="None")
    return by_line or None


_REAL_BY_LINE = _real_blueprint_by_line()
_REAL_LINE = "||p|b300r700r1500"
_pytestmark_real = __import__("pytest").mark.skipif(
    _REAL_BY_LINE is None or _REAL_LINE not in _REAL_BY_LINE,
    reason=(
        "no preflop blueprint bundle on disk "
        "(assets/blueprints/manifest.json) or line absent"
    ),
)


@_pytestmark_real
def test_regression_AA_on_path_100bb_residual_intact() -> None:
    """REGRESSION (size-agnostic AA fix): AA is ON-PATH at the multi-size 4-bet
    line ``||p|b300r700r1500`` on the REAL 100BB/anteNone blueprint — shown
    normally (reason None), NOT suppressed, NOT dimmed, residual intact.

    AA 3-bets ~98% but almost purely to a DIFFERENT size than the displayed
    ``r700`` token; the size-agnostic reach credits its total aggression mass."""
    by_line = _REAL_BY_LINE
    assert by_line is not None
    node = by_line[_REAL_LINE]
    assert "AA" in node, "AA missing at the 4-bet line"
    reasons = mark_off_path_with_reason(by_line, _REAL_LINE, list(node.keys()))
    sup = mark_off_path(by_line, _REAL_LINE, list(node.keys()))
    lc = low_confidence_signal(by_line, _REAL_LINE, list(node.keys()))
    assert reasons["AA"] is None, f"AA must be on-path, got {reasons['AA']!r}"
    assert sup["AA"] is False
    assert lc["AA"] is False


@_pytestmark_real
def test_regression_AA_residual_preserved_by_clean_100bb() -> None:
    """API consistency: ``clean_off_path`` / ``strategy_table`` PRESERVE AA's
    real residual at the 4-bet line (it is on-path; never overwritten)."""
    by_line = _REAL_BY_LINE
    assert by_line is not None
    cleaned = clean_off_path(by_line, _REAL_LINE)
    aa = cleaned[_REAL_LINE]["AA"]
    assert aa == by_line[_REAL_LINE]["AA"], "AA residual wrongly altered by clean"


# --------------------------------------------------------------------------- #
# Rule: all-in carries over (terminal -> suppress)
# --------------------------------------------------------------------------- #
#
# After a hand goes all-in there is NO further voluntary action, so it is
# out of decisions on EVERY deeper line. The ancestor-dominance walk checks the
# all-in mass (exact ``all_in`` label) the same way it checks fold. The all-in
# mass is NEVER summed into the bet/raise aggregation.


_SYNTH_LINE = "||p|b100r600"  # SB opens b100, BB 3-bets r600 -> SB acts (2 toks)


def _all_in_carryover_by_line() -> dict[str, dict[str, dict[str, float]]]:
    """A tree gating the SB on the displayed line ``||p|b100r600``.

    On ``||p|b100r600`` (SB opens ``b100``, BB 3-bets ``r600``) the actor facing
    the 3-bet is the SB (even token count), so the SB's OWN gating node is the
    root ``||p|``. We pin the root so that ``ALLIN`` jams 100% (-> terminal,
    carries over SUPPRESSED), ``RAISER`` size-raises 100% (-> on-path), and
    ``FOLDER`` folds 100% (-> terminal, suppressed via the fold rule).
    """
    classes = ("ALLIN", "RAISER", "FOLDER")

    def root(cls: str) -> dict[str, float]:
        if cls == "ALLIN":
            return {"fold": 0.0, "call": 0.0, "open_2": 0.0, "all_in": 1.0}
        if cls == "RAISER":
            return {"fold": 0.0, "call": 0.0, "open_2": 1.0, "all_in": 0.0}
        return {"fold": 1.0, "call": 0.0, "open_2": 0.0, "all_in": 0.0}

    return {
        "||p|": {c: root(c) for c in classes},
        "||p|b100": {c: {"fold": 0.0, "call": 1.0} for c in classes},
        _SYNTH_LINE: {c: {"fold": 0.0, "call": 1.0} for c in classes},
    }


def test_all_in_dominant_threshold_mirrors_fold() -> None:
    """The all-in dominance threshold mirrors the fold threshold (0.99)."""
    assert _ALL_IN_DOMINANT_THRESHOLD == _FOLD_DOMINANT_THRESHOLD == 0.99


def test_all_in_not_summed_into_bet_labels_aggregation() -> None:
    """``all_in`` is NEVER folded into the bet/raise aggression mass.

    ``_bet_labels`` returns only ``open_*`` / ``raise_*`` (the size menu), so a
    hand that goes all-in 70% and size-raises 30% credits reach 0.30 on a
    bet/raise token, NOT 1.0.
    """
    node_strat = {
        "open_2": {},
        "open_3": {},
        "all_in": {},
        "call": {},
        "fold": {},
    }
    node = {"X": node_strat}
    labels = _bet_labels(node)
    assert "all_in" not in labels
    assert set(labels) == {"open_2", "open_3"}

    by_line = {
        "||p|": {
            "X": {"open_2": 0.1, "open_3": 0.2, "all_in": 0.7, "fold": 0.0}
        },
        "||p|b100": {"X": {"fold": 0.0, "call": 1.0}},
        "||p|b100r600": {"X": {"fold": 0.0, "call": 1.0}},
    }
    from poker_solver.preflop_offpath import reach

    assert abs(reach(by_line, "X", "||p|b100r600") - 0.3) < 1e-9


def test_all_in_ancestor_suppressed_on_size_raise_line() -> None:
    """A hand all-in 100% at an ancestor decision node is SUPPRESSED (reason
    ``all_in``) on a deeper size-raise continuation line; a genuine size-raiser
    is on-path and a folder is suppressed (reason ``folded``)."""
    by_line = _all_in_carryover_by_line()
    line = _SYNTH_LINE
    classes = ["ALLIN", "RAISER", "FOLDER"]
    sup = mark_off_path(by_line, line, classes)
    reasons = mark_off_path_with_reason(by_line, line, classes)
    assert sup["ALLIN"] is True and reasons["ALLIN"] == REASON_ALL_IN
    assert sup["RAISER"] is False and reasons["RAISER"] is None
    assert sup["FOLDER"] is True and reasons["FOLDER"] == REASON_FOLDED


def test_all_in_reach_and_fold_dominant_boolean() -> None:
    """The backward-compat ``reach_and_fold_dominant`` boolean is True for an
    all-in-dominant hand (the all-in block flips it, not just fold)."""
    by_line = _all_in_carryover_by_line()
    rfd = reach_and_fold_dominant(by_line, "ALLIN", _SYNTH_LINE)
    assert rfd is not None
    _reach, blocked = rfd
    assert blocked is True


# --------------------------------------------------------------------------- #
# Reason taxonomy (synthetic, deterministic): None / folded / all_in /
# deviation_low_conf — and the KEY reversal: a call/limp is NOT suppressed.
# --------------------------------------------------------------------------- #


def _reason_by_line() -> dict[str, dict[str, dict[str, float]]]:
    """A tree exercising each reason at the SB's OWN (root) gating node.

    The displayed line is ``||p|b100r600`` (SB opens ``b100``, BB 3-bets
    ``r600``), so the actor facing the 3-bet is the SB and its OWN gating node is
    the root ``||p|``. Per-class root strategy:
      * FOLDER   — folds 100%             -> ``folded`` (terminal, suppressed)
      * SHOVER   — all-in 100%            -> ``all_in`` (terminal, suppressed)
      * CALLER   — calls 100%             -> ``deviation_low_conf`` (SHOWN dimmed)
      * MIXER    — size-raises 0.4% only  -> ``deviation_low_conf`` (SHOWN dimmed)
      * AGGRO    — size-raises 100%       -> on-path (None)
    """
    classes = ("FOLDER", "SHOVER", "CALLER", "MIXER", "AGGRO")

    def root(cls: str) -> dict[str, float]:
        if cls == "FOLDER":
            return {"fold": 1.0, "call": 0.0, "open_2": 0.0, "all_in": 0.0}
        if cls == "SHOVER":
            return {"fold": 0.0, "call": 0.0, "open_2": 0.0, "all_in": 1.0}
        if cls == "CALLER":
            return {"fold": 0.0, "call": 1.0, "open_2": 0.0, "all_in": 0.0}
        if cls == "MIXER":
            # Tiny aggression mass -> below the reach threshold but NOT fold- or
            # all-in-dominant -> non-terminal deviation_low_conf.
            return {"fold": 0.3, "call": 0.296, "open_2": 0.004, "all_in": 0.4}
        # AGGRO size-raises 100% -> on-path.
        return {"fold": 0.0, "call": 0.0, "open_2": 1.0, "all_in": 0.0}

    return {
        "||p|": {c: root(c) for c in classes},
        "||p|b100": {c: {"fold": 0.0, "call": 1.0} for c in classes},
        _SYNTH_LINE: {c: {"fold": 0.0, "call": 1.0} for c in classes},
    }


def test_reason_mapping_each_code() -> None:
    """Each reason code is produced by its archetype; the in-range aggressor is
    ``None``. The KEY reversal: a 100% caller is ``deviation_low_conf`` (SHOWN
    dimmed), NOT suppressed."""
    by_line = _reason_by_line()
    line = _SYNTH_LINE
    classes = ["FOLDER", "SHOVER", "CALLER", "MIXER", "AGGRO"]
    reasons = mark_off_path_with_reason(by_line, line, classes)
    assert reasons["FOLDER"] == REASON_FOLDED
    assert reasons["SHOVER"] == REASON_ALL_IN
    assert reasons["CALLER"] == REASON_DEVIATION_LOW_CONF
    assert reasons["MIXER"] == REASON_DEVIATION_LOW_CONF
    assert reasons["AGGRO"] is None


def test_suppress_and_dim_split() -> None:
    """``mark_off_path`` (SUPPRESS) is True ONLY for terminal folded/all_in;
    ``low_confidence_signal`` is True ONLY for the shown deviations."""
    by_line = _reason_by_line()
    line = _SYNTH_LINE
    classes = ["FOLDER", "SHOVER", "CALLER", "MIXER", "AGGRO"]
    sup = mark_off_path(by_line, line, classes)
    lc = low_confidence_signal(by_line, line, classes)
    assert sup == {
        "FOLDER": True,
        "SHOVER": True,
        "CALLER": False,
        "MIXER": False,
        "AGGRO": False,
    }
    assert lc == {
        "FOLDER": False,
        "SHOVER": False,
        "CALLER": True,
        "MIXER": True,
        "AGGRO": False,
    }


def test_clean_preserves_caller_and_mixer_residual() -> None:
    """``clean_off_path`` overwrites ONLY FOLDER/SHOVER; CALLER + MIXER + AGGRO
    residuals at the displayed node are preserved verbatim."""
    by_line = _reason_by_line()
    line = _SYNTH_LINE
    cleaned = clean_off_path(by_line, line)
    # The displayed node strategy is {fold:0, call:1.0} for all; preserved for
    # the non-terminal classes, overwritten for the terminal ones.
    assert cleaned[line]["FOLDER"][_FOLD_LABEL] == 1.0
    # SHOVER has no all_in label at the displayed node -> falls back to fold.
    assert cleaned[line]["SHOVER"][_FOLD_LABEL] == 1.0
    for cls in ("CALLER", "MIXER", "AGGRO"):
        assert cleaned[line][cls] == by_line[line][cls], cls


def test_reason_priority_earliest_ancestor_wins() -> None:
    """The EARLIEST blocking ancestor's reason wins across the SB's own nodes.

    On ``||p|b100r600c1500c`` the SB acts at TWO own nodes — the root ``||p|``
    (i=0) and ``||p|b100r600`` (i=2). A hand that folds 100% at the root and
    would shove 100% at the later own node reports ``folded`` (the earlier
    block), not ``all_in``."""
    by_line = {
        "||p|": {"X": {"fold": 1.0, "call": 0.0, "open_2": 0.0, "all_in": 0.0}},
        "||p|b100": {"X": {"fold": 0.0, "call": 1.0}},
        "||p|b100r600": {"X": {"fold": 0.0, "call": 0.0, "all_in": 1.0}},
        "||p|b100r600c": {"X": {"fold": 0.0, "call": 1.0}},
        "||p|b100r600c1500": {"X": {"fold": 0.0, "call": 1.0}},
        "||p|b100r600c1500c": {"X": {"fold": 0.0, "call": 1.0}},
    }
    reasons = mark_off_path_with_reason(by_line, "||p|b100r600c1500c", ["X"])
    assert reasons["X"] == REASON_FOLDED


def test_reason_failsafe_missing_node_is_none() -> None:
    """FAIL-SAFE: a missing prior gating node yields reason ``None`` for all."""
    by_line = _reason_by_line()
    del by_line["||p|"]  # drop the SB's gating node
    reasons = mark_off_path_with_reason(by_line, _SYNTH_LINE, ["AGGRO", "CALLER"])
    assert all(v is None for v in reasons.values())


def test_reason_root_line_all_none() -> None:
    """The root line has no gating ancestors -> every class is on-path
    (reason None)."""
    by_line = _reason_by_line()
    reasons = mark_off_path_with_reason(
        by_line, "||p|", ["FOLDER", "SHOVER", "CALLER", "MIXER", "AGGRO"]
    )
    assert all(v is None for v in reasons.values())


# --------------------------------------------------------------------------- #
# ACCEPTANCE: real 200BB blueprint — A3o / K3s SHOW their dimmed residual
# --------------------------------------------------------------------------- #
#
# At 200BB the BB flat-calls the SB open ~100% with K3s / A3o (a NON-TERMINAL
# deviation — they called, they did NOT fold), so on the subsequent 4-bet line
# ``||p|b500r2100r5300`` they are SHOWN with their real residual but DIMMED
# (low-confidence), NOT suppressed and NOT overwritten by clean_off_path. This
# is the REVERSAL of the prior "A3o/K3s grey as not-in-range" behavior.


def _real_blueprint_by_line_200() -> (
    dict[str, dict[str, dict[str, float]]] | None
):
    """Load the 200BB / anteNone blueprint via the same GUI path."""
    try:
        from ui.blueprint_router import BlueprintRouter, default_asset_dir
    except Exception:  # noqa: BLE001
        return None
    router = BlueprintRouter.from_asset_dir(default_asset_dir())
    if router is None:
        return None
    by_line = router.extract_all_lines(stack_bb=200, ante="None")
    return by_line or None


_REAL_BY_LINE_200 = _real_blueprint_by_line_200()
_REAL_LINE_200 = "||p|b500r2100r5300"
_REAL_OPEN_200 = "||p|b500"  # the BB's open-facing node (1 token -> BB acts)
_pytestmark_real_200 = __import__("pytest").mark.skipif(
    _REAL_BY_LINE_200 is None or _REAL_LINE_200 not in _REAL_BY_LINE_200,
    reason=(
        "no 200BB preflop blueprint bundle on disk "
        "(assets/blueprints/manifest.json) or line absent"
    ),
)


@_pytestmark_real_200
def test_acceptance_k3s_a3o_show_dimmed_residual_200bb() -> None:
    """K3s and A3o flat-call the open ~100% at 200BB (NON-TERMINAL deviation) ->
    NOT suppressed on the 4-bet line; reason ``deviation_low_conf`` with
    low_confidence=True (dimmed), and their residual is NOT folded."""
    by_line = _REAL_BY_LINE_200
    assert by_line is not None
    node = by_line[_REAL_LINE_200]
    classes = list(node.keys())
    reasons = mark_off_path_with_reason(by_line, _REAL_LINE_200, classes)
    sup = mark_off_path(by_line, _REAL_LINE_200, classes)
    lc = low_confidence_signal(by_line, _REAL_LINE_200, classes)
    for cls in ("K3s", "A3o"):
        assert cls in node, f"{cls} missing at the 4-bet line"
        assert reasons[cls] == REASON_DEVIATION_LOW_CONF, (cls, reasons[cls])
        assert sup[cls] is False, f"{cls} must NOT be suppressed (it called)"
        assert lc[cls] is True, f"{cls} must be low-confidence (dimmed)"


@_pytestmark_real_200
def test_acceptance_k3s_a3o_residual_preserved_by_clean_200bb() -> None:
    """ACCEPTANCE: ``clean_off_path`` PRESERVES A3o / K3s residual at the 4-bet
    line (they are NON-TERMINAL deviations, NOT folded) — assert residual
    unchanged byte-for-byte vs the raw projection."""
    by_line = _REAL_BY_LINE_200
    assert by_line is not None
    cleaned = clean_off_path(by_line, _REAL_LINE_200)
    for cls in ("K3s", "A3o"):
        raw = by_line[_REAL_LINE_200][cls]
        got = cleaned[_REAL_LINE_200][cls]
        assert got == raw, f"{cls} residual wrongly overwritten by clean: {got!r}"
        # And it is genuinely a residual (not a degenerate fold=1.0).
        assert got.get(_FOLD_LABEL, 0.0) < 0.99, f"{cls} cleaned to fold (wrong)"


@_pytestmark_real_200
def test_acceptance_genuine_fold_the_open_suppressed_200bb() -> None:
    """A genuine fold-the-open hand (fold ≥99% at ``||p|b500``) is OUT OF THE
    HAND -> reason ``folded``, suppressed, and clean_off_path overwrites it to
    fold. 72o folds the open ~100% at 200BB."""
    by_line = _REAL_BY_LINE_200
    assert by_line is not None
    open_node = by_line[_REAL_OPEN_200]
    # 72o folds the open ~100% -> the canonical fold-the-open hand.
    assert open_node["72o"].get(_FOLD_LABEL, 0.0) >= 0.99, (
        f"72o fold@open = {open_node['72o'].get(_FOLD_LABEL)}"
    )
    node = by_line[_REAL_LINE_200]
    classes = list(node.keys())
    reasons = mark_off_path_with_reason(by_line, _REAL_LINE_200, classes)
    sup = mark_off_path(by_line, _REAL_LINE_200, classes)
    if "72o" in node:
        assert reasons["72o"] == REASON_FOLDED, reasons["72o"]
        assert sup["72o"] is True
        cleaned = clean_off_path(by_line, _REAL_LINE_200)
        assert cleaned[_REAL_LINE_200]["72o"][_FOLD_LABEL] == 1.0


@_pytestmark_real_200
def test_regression_bet_labels_exclude_all_in_real_node_200bb() -> None:
    """On a real blueprint node the bet/raise label set excludes ``all_in`` —
    confirming all-in is never summed into the aggression aggregation."""
    by_line = _REAL_BY_LINE_200
    assert by_line is not None
    node = by_line.get("||p|b500")
    assert node is not None
    labels = _bet_labels(node)
    assert "all_in" not in labels
    assert all(lbl.startswith(("open_", "raise_")) for lbl in labels)
