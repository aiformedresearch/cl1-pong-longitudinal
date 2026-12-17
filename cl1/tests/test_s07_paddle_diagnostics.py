"""Unit tests of s07_paddle_diagnostics: the run-length algorithms, the
tick-based immobility, the end-stop summary, the Iglewicz-Hoaglin and Tukey
helpers, the per-phase flags of Supplementary Fig. 2 on the real impact
runs, `MBI_command`, and `assemble_motor_control` on small synthetic data
with the columns of game_events.parquet, ticks.parquet and
motor_regions.parquet. The figure that reads `motor_control.csv` is tested
in `test_s06_figs.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cl1.s07_paddle_diagnostics import (
    _assert_single_paddle_height,
    _motor_regions_restricted_to_active_game_states,
    assemble_motor_control,
    compute_motor_bias_index,
    endstop_summary,
    iglewicz_hoaglin_z,
    paddle_realized_move_index_for_phase,
    phase_flags,
    same_position_episodes,
    same_position_runs,
    tick_immobility,
)

_Z_THR = 3.5


def _identity(folder: str, phase: str = "G1") -> dict:
    return {
        "folder_utc": folder,
        "measure_id": f"pong_{folder}",
        "phase": phase,
        "phase_ordinal": 0,
        "physical_execution_id": f"exec_{folder}",
    }


def test_same_position_runs_matches_primary_algorithm() -> None:
    positions = [10, 10, 10, 50, 50, 90]
    assert same_position_runs(positions, tol=2.0) == 3


def test_same_position_episodes_partitions_greedily() -> None:
    times = [0, 1, 2, 3, 4, 5]
    positions = [10, 10, 10, 50, 50, 90]

    episodes = same_position_episodes(times, positions, tol=2.0)

    assert episodes == [(3, 0, 2), (2, 3, 4), (1, 5, 5)]


def test_same_position_episodes_can_be_shorter_than_same_position_runs() -> None:
    times = [0, 1, 2]
    positions = [0, 1, 2]  # tol=1: 0-1 within tol, 1-2 within tol, 0-2 not

    assert same_position_runs(positions, tol=1.0) == 2
    assert same_position_episodes(times, positions, tol=1.0) == [(2, 0, 1), (1, 2, 2)]


def test_tick_immobility_exact_equality_dwell() -> None:
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    positions = [5, 5, 5, 5, 8, 8, 9]

    # min_episode_ticks=1: no filtering, every run (however short) counts,
    # with no three-tick minimum.
    max_dwell, fraction = tick_immobility(times, positions, min_episode_ticks=1)

    assert max_dwell == pytest.approx(0.3)
    assert fraction == pytest.approx(0.4 / 0.6)


def test_tick_immobility_min_episode_ticks_floor() -> None:
    """Only runs of at least `min_episode_ticks` ticks count toward
    max_dwell/total_dwell. Same fixture as above, but the 2-tick (8, 8)
    run does not qualify at design.yaml's min_episode_ticks=3, so it drops
    out of the fraction while the 4-tick run (already >= 3) is unaffected."""
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    positions = [5, 5, 5, 5, 8, 8, 9]

    max_dwell, fraction = tick_immobility(times, positions, min_episode_ticks=3)

    assert max_dwell == pytest.approx(0.3)
    assert fraction == pytest.approx(0.3 / 0.6)


def test_tick_immobility_empty_and_single_tick() -> None:
    assert tick_immobility([], [], min_episode_ticks=3) == (0.0, pytest.approx(float("nan"), nan_ok=True))
    max_dwell, fraction = tick_immobility([1.0], [42.0], min_episode_ticks=3)
    assert max_dwell == 0.0
    assert fraction != fraction  # nan


def test_endstop_summary() -> None:
    raw = [0, 0, 225, 225, 225, 100]

    fraction, which = endstop_summary(raw, low=0, high=225)

    assert fraction == pytest.approx(5 / 6)
    assert which == "both"


def test_endstop_summary_none_and_both() -> None:
    assert endstop_summary([100, 150, 200], low=0, high=225) == (0.0, "none")
    fraction, which = endstop_summary([0, 225], low=0, high=225)
    assert fraction == pytest.approx(1.0)
    assert which == "both"


# Iglewicz-Hoaglin z / MAD+Tukey outliers


def test_iglewicz_hoaglin_z_mad_path() -> None:
    x = [1, 2, 2, 3, 3, 3, 4, 4, 5, 50]  # non-degenerate MAD
    z, scale = iglewicz_hoaglin_z(x)
    assert scale == "MAD"
    med, mad = 3.0, 1.0  # median=3, MAD(|x-3|)=1
    assert z == pytest.approx([0.6745 * (v - med) / mad for v in x])


def test_iglewicz_hoaglin_z_meanad_fallback_when_mad_zero() -> None:
    # median=2, |x-2| = [2,0,0,0,2] -> MAD=0, MeanAD fallback used.
    x = [0.0, 2.0, 2.0, 2.0, 4.0]
    z, scale = iglewicz_hoaglin_z(x)
    assert scale == "MeanAD"
    meanad = sum(abs(v - 2.0) for v in x) / len(x)
    assert z == pytest.approx([(v - 2.0) / (1.2533141 * meanad) for v in x])


def test_iglewicz_hoaglin_z_degenerate_all_identical_never_raises() -> None:
    z, scale = iglewicz_hoaglin_z([7.0, 7.0, 7.0])
    assert scale == "degenerate"
    assert z == [0.0, 0.0, 0.0]


def test_phase_flags_known_vector() -> None:
    x = [1, 2, 2, 3, 3, 3, 4, 4, 5, 50]
    flags, scale = phase_flags(x, z_thr=_Z_THR, iqr_k=1.5)
    assert flags == [False] * 9 + [True]
    assert scale == "MAD"


def test_phase_flags_need_both_the_z_and_the_tukey_fence() -> None:
    # 150 is beyond the Tukey fence (Q3 + 1.5 IQR = 135) but its z is 2.83 < 3.5
    x = [0, 10, 20, 30, 40, 50, 60, 70, 80, 150]
    flags, _ = phase_flags(x, z_thr=_Z_THR, iqr_k=1.5)
    assert flags == [False] * 10


def test_phase_flags_degenerate_or_short_never_flag() -> None:
    assert phase_flags([5, 5, 5, 5, 5], z_thr=_Z_THR, iqr_k=1.5) == ([False] * 5, "degenerate")
    assert phase_flags([1, 1000], z_thr=_Z_THR, iqr_k=1.5)[0] == [False, False]


def test_phase_flags_on_the_real_impact_runs_mark_four_sessions() -> None:
    """The 78 phase rows of the campaign: ball_impact_run flags only the
    run of 21 in pong_013 REST (MeanAD scale); paddle_impact_run flags five
    phases (MAD scale). Four sessions in all, each flag on its own phase."""
    runs = pd.read_csv(Path(__file__).parent / "fixtures" / "motor_control_impact_runs.csv")
    design = yaml.safe_load((Path(__file__).parents[1] / "design.yaml").read_text(encoding="utf-8"))
    cfg = design["qc"]["descriptive_z"]["phase_flag"]
    assert len(runs) == 78
    flagged = {}
    for signal in cfg["signals"]:
        flags, scale = phase_flags(runs[signal].tolist(), z_thr=cfg["z_thr"], iqr_k=cfg["tukey_conjunction"]["iqr_k"])
        flagged[signal] = (scale, runs.loc[flags, ["measure_id", "phase", signal]].values.tolist())
    assert flagged["ball_impact_run"] == ("MeanAD", [["pong_013", "REST", 21]])
    assert flagged["paddle_impact_run"] == (
        "MAD",
        [["pong_016", "G1", 28], ["pong_020", "G1", 52], ["pong_020", "REST", 32], ["pong_020", "G2", 28], ["pong_023", "REST", 31]],
    )
    sessions = {row[0] for _, rows in flagged.values() for row in rows}
    assert sessions == {"pong_013", "pong_016", "pong_020", "pong_023"}


# MBI_command


def test_compute_motor_bias_index_sign_convention() -> None:
    identity = _identity("s1")
    rows = [
        {**identity, "paddle_action_down_value": 5.0, "paddle_action_up_value": 1.0},  # down wins -> command=-5 -> "down"
        {**identity, "paddle_action_down_value": 1.0, "paddle_action_up_value": 5.0},  # up wins -> command=+5 -> "up"
        {**identity, "paddle_action_down_value": 0.0, "paddle_action_up_value": 0.0},  # tie -> command=0 -> null
        {**identity, "paddle_action_down_value": np.nan, "paddle_action_up_value": 1.0},  # missing -> null
    ]
    motor_regions = pd.DataFrame(rows)

    result = compute_motor_bias_index(motor_regions, expected_identities=[identity], zero_tol=0.0)

    row = result.iloc[0]
    assert row["n_up"] == 1
    assert row["n_down"] == 1
    assert row["n_null"] == 2
    assert row["n_ticks"] == 4
    assert row["MBI_command"] == pytest.approx(0.0)  # (1-1)/(1+1)
    assert row["MBI_command_na_reason"] is None


def test_compute_motor_bias_index_down_wins_is_a_down_tick() -> None:
    # +y is up in the game and in the recordings.
    # down_value wins -> command = -down_value (negative) -> paddle y
    # decreases -> "down".
    identity = _identity("s1")
    rows = [{**identity, "paddle_action_down_value": 5.0, "paddle_action_up_value": 1.0}]
    result = compute_motor_bias_index(pd.DataFrame(rows), expected_identities=[identity], zero_tol=0.0)
    row = result.iloc[0]
    assert row["n_up"] == 0
    assert row["n_down"] == 1
    assert row["MBI_command"] == pytest.approx(-1.0)


def test_compute_motor_bias_index_up_wins_is_an_up_tick() -> None:
    # up_value wins -> command = +up_value (positive) -> paddle y
    # increases -> "up" (same convention as above).
    identity = _identity("s1")
    rows = [{**identity, "paddle_action_down_value": 1.0, "paddle_action_up_value": 5.0}]
    result = compute_motor_bias_index(pd.DataFrame(rows), expected_identities=[identity], zero_tol=0.0)
    row = result.iloc[0]
    assert row["n_up"] == 1
    assert row["n_down"] == 0
    assert row["MBI_command"] == pytest.approx(1.0)


def test_compute_motor_bias_index_na_when_no_signal() -> None:
    identity = _identity("s1")
    rows = [{**identity, "paddle_action_down_value": 0.0, "paddle_action_up_value": 0.0}]
    motor_regions = pd.DataFrame(rows)

    result = compute_motor_bias_index(motor_regions, expected_identities=[identity], zero_tol=0.0)

    row = result.iloc[0]
    assert row["n_up"] == 0 and row["n_down"] == 0
    assert row["MBI_command"] != row["MBI_command"]  # NaN
    assert row["MBI_command_na_reason"] == "n_up_plus_n_down_eq_0"


def test_compute_motor_bias_index_missing_identity_gets_zero_ticks() -> None:
    """An identity with no motor_regions rows at all still gets a row."""
    identity = _identity("s1")
    motor_regions = pd.DataFrame(columns=["paddle_action_down_value", "paddle_action_up_value", *identity.keys()])

    result = compute_motor_bias_index(motor_regions, expected_identities=[identity], zero_tol=0.0)

    assert len(result) == 1
    assert result.iloc[0]["n_ticks"] == 0
    assert result.iloc[0]["MBI_command_na_reason"] == "n_up_plus_n_down_eq_0"


def test_compute_motor_bias_index_stops_on_a_non_numeric_command() -> None:
    """A command value that is not a number stops the run: it is never
    read as a missing value and counted as a null tick."""
    identity = _identity("s1")
    rows = [{**identity, "paddle_action_down_value": "x", "paddle_action_up_value": 1.0}]
    with pytest.raises(ValueError):
        compute_motor_bias_index(pd.DataFrame(rows), expected_identities=[identity], zero_tol=0.0)


def test_assert_single_paddle_height() -> None:
    """The realized move index reads the lower edge of the paddle, so a
    change of paddle height stops the run (design.yaml excludes
    height_change and no rule for it is implemented)."""
    one_height = pd.DataFrame({"paddle_y_raw": [0.0, 10.0], "paddle_centre_y": [112.5, 122.5]})
    _assert_single_paddle_height(one_height)
    two_heights = pd.DataFrame({"paddle_y_raw": [0.0, 10.0], "paddle_centre_y": [112.5, 132.5]})
    with pytest.raises(RuntimeError, match="paddle height takes 2 values"):
        _assert_single_paddle_height(two_heights)


def test_motor_regions_restricted_to_active_game_states_excludes_reset_pause_postgame() -> None:
    """A motor_regions tick decoded while the last known game_state was
    RESET/PAUSED/POST_GAME must not count toward MBI_command. The game
    repeats the last decoded command through a pause rather than emitting
    a zero, so the tick must be excluded from the denominator, not read as
    a real "up"/"down" tick."""
    identity = _identity("s1")
    ticks = pd.DataFrame(
        _make_phase_ticks(identity, [0.0, 0.0], [0.0, 1.0], game_state="BALL_BELOW_PADDLE")
        + _make_phase_ticks(identity, [0.0], [2.0], game_state="RESET")
    )
    motor_regions = pd.DataFrame(
        [
            # last game_state at or before t=0.5 is BALL_BELOW_PADDLE (motor-active) -> kept
            {**identity, "timestamp_s": 0.5, "paddle_action_down_value": 1.0, "paddle_action_up_value": 5.0},
            # last game_state at or before t=2.5 is RESET -> excluded
            {**identity, "timestamp_s": 2.5, "paddle_action_down_value": 1.0, "paddle_action_up_value": 5.0},
        ]
    )

    restricted = _motor_regions_restricted_to_active_game_states(motor_regions, ticks)
    assert len(restricted) == 1
    assert restricted.iloc[0]["timestamp_s"] == pytest.approx(0.5)

    result = compute_motor_bias_index(restricted, expected_identities=[identity], zero_tol=0.0)
    row = result.iloc[0]
    assert row["n_ticks"] == 1
    assert row["n_up"] == 1
    assert row["n_down"] == 0
    assert row["MBI_command"] == pytest.approx(1.0)


# paddle_realized_move_index


def test_paddle_realized_move_index_sign_convention() -> None:
    # raw: 0 -> 5 (up, +y) -> 5 (zero, motor) -> 2 (down, -y)
    times = [0.0, 0.1, 0.2, 0.3]
    raw = [0, 5, 5, 2]
    states = ["BALL_BELOW_PADDLE"] * 4

    result = paddle_realized_move_index_for_phase(times, raw, states)

    assert result["n_down_realized"] == 1
    assert result["n_up_realized"] == 1
    assert result["n_zero_realized"] == 1
    assert result["n_excluded_non_motor_realized"] == 0
    assert result["n_deltas_realized"] == 3
    assert result["paddle_realized_move_index"] == pytest.approx(0.0)  # (1-1)/(1+1)
    assert result["paddle_realized_move_index_na_reason"] is None


def test_paddle_realized_move_index_excludes_reset_jump() -> None:
    # A POST_GAME plateau at 100, then a RESET tick that snaps the raw
    # position straight back to 0. That jump is a programmatic reset,
    # never a "down" command, and must not enter any of the three buckets.
    times = [0.0, 0.1, 0.2, 0.3]
    raw = [100, 100, 0, 3]
    states = ["POST_GAME", "POST_GAME", "RESET", "BALL_BELOW_PADDLE"]

    result = paddle_realized_move_index_for_phase(times, raw, states)

    # t=1 (POST_GAME, Δ=0): excluded, frozen/non-motor
    # t=2 (RESET, Δ=-100): excluded, the reset jump itself
    # t=3 (BALL_BELOW_PADDLE, Δ=+3): a genuine "up" motor tick (+y is up
    # in the game's physics)
    assert result["n_excluded_non_motor_realized"] == 2
    assert result["n_up_realized"] == 1
    assert result["n_down_realized"] == 0
    assert result["n_zero_realized"] == 0
    assert result["paddle_realized_move_index"] == pytest.approx(1.0)  # (1-0)/(1+0): all-up -> +1


def test_paddle_realized_move_index_na_when_no_signal() -> None:
    result = paddle_realized_move_index_for_phase([0.0], [10], ["BALL_BELOW_PADDLE"])
    assert result["n_deltas_realized"] == 0
    assert result["paddle_realized_move_index"] != result["paddle_realized_move_index"]  # NaN
    assert result["paddle_realized_move_index_na_reason"] == "n_up_plus_n_down_eq_0"


def test_paddle_realized_move_index_unrecognised_game_state_raises() -> None:
    with pytest.raises(AssertionError):
        paddle_realized_move_index_for_phase([0.0, 0.1], [0, 5], ["BALL_BELOW_PADDLE", "SOMETHING_ELSE"])


# assemble_motor_control


def _make_phase_events(identity: dict, ball_positions, paddle_positions, raw, times) -> list[dict]:
    return [
        {**identity, "timestamp_s": t, "kind": "HIT", "ball_y": b, "paddle_y_raw": r, "paddle_centre_y": p}
        for t, b, p, r in zip(times, ball_positions, paddle_positions, raw)
    ]


def _make_phase_ticks(identity: dict, positions, times, game_state: str = "BALL_BELOW_PADDLE") -> list[dict]:
    return [
        {**identity, "timestamp_s": t, "game_state": game_state, "ball_y": 0.0, "paddle_y_raw": 0, "paddle_centre_y": p}
        for t, p in zip(times, positions)
    ]


def _make_phase_motor_regions(identity: dict, n: int) -> list[dict]:
    return [
        {**identity, "timestamp_s": float(i), "paddle_action_down_value": 0.0, "paddle_action_up_value": 0.0}
        for i in range(n)
    ]


def test_assemble_motor_control_end_to_end() -> None:
    folders = ["s1", "s2", "s3"]
    paddle_runs_target = {"s1": 2, "s2": 3, "s3": 4}  # median 3, MAD 1 -> non-degenerate z

    events_rows: list[dict] = []
    ticks_rows: list[dict] = []
    motor_rows: list[dict] = []
    identities = []
    for folder in folders:
        identity = _identity(folder)
        identities.append(identity)
        n = paddle_runs_target[folder]
        paddle_positions = [10.0] * n + [50.0]
        ball_positions = [0.0] * (n + 1)
        raw = [0] * n + [100]
        times = list(range(n + 1))
        events_rows += _make_phase_events(identity, ball_positions, paddle_positions, raw, times)
        ticks_rows += _make_phase_ticks(identity, [10.0] * n + [50.0], [t * 0.1 for t in times])
        motor_rows += _make_phase_motor_regions(identity, 3)

    game_events = pd.DataFrame(events_rows)
    ticks = pd.DataFrame(ticks_rows)
    motor_regions = pd.DataFrame(motor_rows)

    motor_control = assemble_motor_control(
        game_events, ticks, motor_regions,
        expected_identities=identities,
        tol_px=2.0, flag_z_thr=_Z_THR, flag_iqr_k=1.5, mbi_zero_tol=0.0, min_episode_ticks=1,
        endstop_positions_px=(0, 225),
    )

    assert len(motor_control) == 3
    by_folder = motor_control.set_index("folder_utc")
    for folder, n in paddle_runs_target.items():
        assert by_folder.loc[folder, "paddle_impact_run"] == n
        assert by_folder.loc[folder, "ball_impact_run"] == n + 1  # all ball_y==0.0 -> one run of n+1

    # session-level z broadcast onto every phase row of that session.
    # ball_impact_run is n+1 per session (3, 4, 5), also non-degenerate.
    assert set(motor_control["paddle_impact_run_z_scale"]) == {"MAD"}
    assert set(motor_control["ball_impact_run_z_scale"]) == {"MAD"}

    # per-phase flags: three phases are too few for a Tukey fence to flag anything
    assert not motor_control["ball_impact_run_flag"].any() and not motor_control["paddle_impact_run_flag"].any()

    # MBI: all-zero motor_regions -> everything null -> NA with reason
    assert motor_control["MBI_command"].isna().all()
    assert set(motor_control["MBI_command_na_reason"]) == {"n_up_plus_n_down_eq_0"}


def test_assemble_motor_control_phase_with_zero_hits_still_emits_row() -> None:
    g1 = _identity("s1", phase="G1")
    rest = _identity("s1", phase="REST")

    events_rows = _make_phase_events(g1, [0.0, 0.0], [10.0, 10.0], [0, 0], [0, 1])  # REST: zero HIT rows
    ticks_rows = _make_phase_ticks(g1, [10.0, 10.0], [0.0, 0.1]) + _make_phase_ticks(rest, [20.0, 20.0], [0.0, 0.1])
    motor_rows = _make_phase_motor_regions(g1, 2) + _make_phase_motor_regions(rest, 2)

    motor_control = assemble_motor_control(
        pd.DataFrame(events_rows), pd.DataFrame(ticks_rows), pd.DataFrame(motor_rows),
        expected_identities=[g1, rest],
        tol_px=2.0, flag_z_thr=_Z_THR, flag_iqr_k=1.5, mbi_zero_tol=0.0, min_episode_ticks=1,
        endstop_positions_px=(0, 225),
    )

    assert set(motor_control["phase"]) == {"G1", "REST"}
    rest_row = motor_control[motor_control["phase"] == "REST"].iloc[0]
    assert rest_row["paddle_impact_run"] == 0
    assert rest_row["ball_impact_run"] == 0
    assert rest_row["n_episodes_k3"] == 0
    assert rest_row["endstop_which"] == "none"
    assert rest_row["immobile_max_run_s"] == pytest.approx(0.1)


def test_assemble_motor_control_stops_on_a_phase_without_ticks() -> None:
    """A phase with no tick stops the run: its immobile_max_run_s is never
    written as 0."""
    g1 = _identity("s1", phase="G1")
    rest = _identity("s1", phase="REST")
    events_rows = _make_phase_events(g1, [0.0, 0.0], [10.0, 10.0], [0, 0], [0, 1])
    ticks_rows = _make_phase_ticks(g1, [10.0, 10.0], [0.0, 0.1])  # REST: no tick
    motor_rows = _make_phase_motor_regions(g1, 2) + _make_phase_motor_regions(rest, 2)
    with pytest.raises(KeyError):
        assemble_motor_control(
            pd.DataFrame(events_rows), pd.DataFrame(ticks_rows), pd.DataFrame(motor_rows),
            expected_identities=[g1, rest],
            tol_px=2.0, flag_z_thr=_Z_THR, flag_iqr_k=1.5, mbi_zero_tol=0.0, min_episode_ticks=1,
            endstop_positions_px=(0, 225),
        )


def test_main_checks_the_motor_rules_of_design_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`main()` checks design.yaml `motor` before reading any output, so a
    changed `command_rule` stops it with RuntimeError."""
    from cl1 import s07_paddle_diagnostics as s07

    design = yaml.safe_load(s07._DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    design["motor"]["command_rule"] = "proportional"
    design_path = tmp_path / "design.yaml"
    design_path.write_text(yaml.safe_dump(design), encoding="utf-8")
    monkeypatch.setattr(s07, "_DEFAULT_DESIGN_YAML_PATH", design_path)
    monkeypatch.setattr(s07, "_DEFAULT_OUTPUT_DIR", tmp_path / "output")
    with pytest.raises(RuntimeError, match="command_rule"):
        s07.main()


@pytest.mark.parametrize(
    "path, value",
    [
        (("qc", "descriptive_z", "constants", "meanad"), 1.25),
        (("qc", "long_dwell", "zero_tolerance_px"), 1),
        (("qc", "descriptive_z", "phase_flag", "affects_analysis_set"), True),
    ],
)
def test_main_stops_on_a_value_the_code_does_not_implement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: tuple[str, ...], value: object
) -> None:
    """The design.yaml keys of a rule that s07 implements one way only stop
    `main()` when they change, before any output is read."""
    from cl1 import s07_paddle_diagnostics as s07

    design = yaml.safe_load(s07._DEFAULT_DESIGN_YAML_PATH.read_text(encoding="utf-8"))
    node = design
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    design_path = tmp_path / "design.yaml"
    design_path.write_text(yaml.safe_dump(design), encoding="utf-8")
    monkeypatch.setattr(s07, "_DEFAULT_DESIGN_YAML_PATH", design_path)
    monkeypatch.setattr(s07, "_DEFAULT_OUTPUT_DIR", tmp_path / "output")
    with pytest.raises(RuntimeError, match=path[-1]):
        s07.main()
