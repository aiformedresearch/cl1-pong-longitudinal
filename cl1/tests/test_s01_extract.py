"""Unit tests of s01_extract that need no .h5 file: game events from
transitions, the per-table timestamp bases, introspection_asserts, the
channel partition, the ground-silence check and the event tables.
read_recording itself needs the SDK and a recording, so it is not unit
tested.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from cl1.s01_extract import (
    GamestateTick,
    RawEventTable,
    TableTimestampBase,
    TimestampBase,
    extract_game_events,
    introspection_asserts,
    resolve_timestamps,
)
from cl1.s01_extract import (
    _assert_ground_reference_silent,
    _assert_session_plan_coherent,
    _assert_timestamp_units,
    _classify_table_timestamps,
    _filter_measuring_events,
    _resolve_channel_partition,
    _resolve_execution_identity,
    _resolve_position_keys,
    _stim_event_timestamps,
)


def _synthetic_ticks(state_run_lengths: list[tuple[str, int]]) -> list[GamestateTick]:
    """Build a synthetic gamestate tick stream from a list of
    (game_state, run_length) pairs, each expanded into `run_length`
    consecutive ticks holding that same game_state, so that a test can hold
    a state for more than one tick.
    """
    ticks: list[GamestateTick] = []
    t = 0.0
    for state, run_length in state_run_lengths:
        for _ in range(run_length):
            ticks.append(
                GamestateTick(
                    timestamp_s=t,
                    game_state=state,
                    ball_y=100.0 + t,  # arbitrary, distinguishable per tick
                    paddle_y_raw=200.0 + t,
                    paddle_centre_y=200.0 + t,
                    paddle_y_vel_px_per_frame=0.0,
                    expected_hit_pos_y_px=100.0 + t,
                )
            )
            t += 0.01  # ~100 Hz, matching the platform's update_frequency_hz
    return ticks


def test_game_events_count_transitions_not_ticks() -> None:
    """Game events are transitions, not ticks.

    Build a synthetic gamestate tick stream where the same game_state
    value (e.g. a pause between rallies) persists for a variable number
    of ticks, interspersed with transitions into BALL_HIT_PADDLE and
    BALL_MISS. Assert that the HIT/MISS counts written to
    game_events.parquet depend only on the number of state
    transitions, not on how many ticks a pause lasts: lengthening a pause in
    the synthetic fixture must leave the HIT/MISS counts unchanged.
    """
    # Two HITs and one MISS, with each target state held for a short run
    # of ticks (a short "pause"), interspersed with an unrelated state.
    short_pause = _synthetic_ticks(
        [
            ("IDLE", 1),
            ("BALL_HIT_PADDLE", 2),
            ("IN_PLAY", 1),
            ("BALL_HIT_PADDLE", 2),
            ("IN_PLAY", 1),
            ("BALL_MISS", 3),
            ("POST_GAME", 1),
        ]
    )
    # Same sequence of states, but every pause is two-plus orders of
    # magnitude longer: only the run lengths change.
    long_pause = _synthetic_ticks(
        [
            ("IDLE", 1),
            ("BALL_HIT_PADDLE", 200),
            ("IN_PLAY", 1),
            ("BALL_HIT_PADDLE", 500),
            ("IN_PLAY", 1),
            ("BALL_MISS", 900),
            ("POST_GAME", 1),
        ]
    )

    events_short = extract_game_events(short_pause)
    events_long = extract_game_events(long_pause)

    counts_short = Counter(event.kind for event in events_short)
    counts_long = Counter(event.kind for event in events_long)

    assert counts_short == {"HIT": 2, "MISS": 1}
    assert counts_long == {"HIT": 2, "MISS": 1}
    assert counts_short == counts_long, (
        "lengthening a pause must not change the HIT/MISS counts "
        "(game events are transitions, not ticks)"
    )

    # Negative control: naively
    # counting ticks whose state is BALL_HIT_PADDLE/BALL_MISS (instead of
    # transitions into that state) inflates the long-pause count by ~2
    # orders of magnitude relative to the correct transition count.
    naive_tick_count_long = sum(
        1 for tick in long_pause if tick.game_state in _target_states()
    )
    correct_transition_count_long = counts_long["HIT"] + counts_long["MISS"]
    assert naive_tick_count_long == 200 + 500 + 900  # 1600 ticks
    assert correct_transition_count_long == 3  # 2 HIT + 1 MISS, regardless of run length
    assert naive_tick_count_long != correct_transition_count_long


def _target_states() -> tuple[str, str]:
    return ("BALL_HIT_PADDLE", "BALL_MISS")


def test_classify_table_timestamps_relative_and_absolute() -> None:
    """A table's raw first/last timestamp must fall in exactly
    one of [0, duration_frames] (relative) or [start_timestamp,
    end_timestamp] (absolute), classified from its own observed range,
    never assumed from a file-level flag."""
    common = dict(duration_frames=1000, start_timestamp=1_000_000, end_timestamp=1_001_000)

    relative = _classify_table_timestamps(timestamps=[0, 500, 999], table_name="spikes", **common)
    assert relative.classification == "relative"
    assert relative.offset == 1_000_000

    absolute = _classify_table_timestamps(
        timestamps=[1_000_100, 1_000_900], table_name="spikes", **common
    )
    assert absolute.classification == "absolute"
    assert absolute.offset == 0


def test_classify_table_timestamps_empty_table() -> None:
    """`stims` can be empty (e.g. a REST phase with
    no stimulation of its own): nothing to classify, not an error and
    not defaulted to either base."""
    empty = _classify_table_timestamps(
        timestamps=[], duration_frames=1000, start_timestamp=1_000_000, end_timestamp=1_001_000,
        table_name="stims",
    )
    assert empty.classification == "empty"


def test_classify_table_timestamps_neither_range_raises() -> None:
    with pytest.raises(ValueError, match="do not reconcile"):
        _classify_table_timestamps(
            timestamps=[500_000], duration_frames=1000, start_timestamp=1_000_000,
            end_timestamp=1_001_000, table_name="spikes",
        )


def test_resolve_timestamps_reconciles_each_table_independently() -> None:
    """Each table is reconciled on its own range (relative or absolute).

    On the recordings (pong_016 G1), with the
    file-level flag true, spikes/stims and the gamestate data-stream
    index all reconcile as relative: the "data-stream index is always
    absolute" asymmetry the vendor SDK's source documents does not hold
    on our files. This test constructs a case where spikes/stims and the
    gamestate index have opposite empirical classifications, and asserts
    each table gets its own offset, never one assumed from the other or
    from `file_format["stim_and_spike_timestamps_relative_to_start"]`
    (which `resolve_timestamps` does not read: session_meta.json keeps it
    as provenance only).
    """
    sampling_frequency = 25_000.0
    duration_frames = 10_000_000
    start_timestamp = 12_500_000
    end_timestamp = start_timestamp + duration_frames

    attrs = {
        "sampling_frequency": sampling_frequency,
        "duration_frames": duration_frames,
        "start_timestamp": start_timestamp,
        "end_timestamp": end_timestamp,
    }

    # spikes/stims stored relative to start_timestamp; gamestate index
    # stored as absolute frame counts: opposite bases, in one file.
    raw_spike_relative = 50_000  # 2.0 s after start, relative encoding
    raw_tick_absolute = start_timestamp + 50_000  # same physical instant, absolute encoding

    base = resolve_timestamps(
        attrs,
        spikes_timestamps=[raw_spike_relative],
        stims_timestamps=[raw_spike_relative],
        gamestate_timestamps=[raw_tick_absolute],
        motor_regions_timestamps=[raw_tick_absolute],
    )

    assert base.spikes.classification == "relative"
    assert base.stims.classification == "relative"
    assert base.gamestate_index.classification == "absolute"
    assert base.motor_regions.classification == "absolute"

    expected_seconds = (start_timestamp + 50_000) / sampling_frequency
    assert base.to_seconds(raw_spike_relative, table="spikes") == pytest.approx(expected_seconds)
    assert base.to_seconds(raw_spike_relative, table="stims") == pytest.approx(expected_seconds)
    assert base.to_seconds(raw_tick_absolute, table="gamestate_index") == pytest.approx(expected_seconds)
    assert base.to_seconds(raw_tick_absolute, table="motor_regions") == pytest.approx(expected_seconds)

    # Negative control: applying spikes' offset to the gamestate-index raw
    # value (assuming one table's base for another's) must not reproduce
    # the correct seconds value.
    wrongly_offset = base.to_seconds(raw_tick_absolute, table="spikes")
    assert wrongly_offset != pytest.approx(expected_seconds)


def test_resolve_timestamps_requires_start_and_end_timestamp() -> None:
    attrs = {"sampling_frequency": 1.0, "duration_frames": 10}
    with pytest.raises(KeyError, match="start_timestamp"):
        resolve_timestamps(
            attrs,
            spikes_timestamps=[0],
            stims_timestamps=[0],
            gamestate_timestamps=[0],
            motor_regions_timestamps=[0],
        )


# introspection_asserts
#
# Position-key fixtures below encode a candidate key name (e.g. "y") for
# the resolution/validation logic. The real key ("y_px") is confirmed
# separately in test_resolve_position_keys_real_key_y_px. Channel-partition
# fixtures use `layout: "common"`, the one layout confirmed on real data
# (pong_012) and the only one `_resolve_channel_partition` resolves (see the
# comment block above that function).


_MEASURING_IDS = sorted(set(range(64)) - {0, 4, 7, 56, 63})
"""The 59 explicit measuring IDs: 0..63 minus the 4
ground corners and the 1 reference channel. Shared by every test below
that needs `expected_channels`, so a list built from `range(n)` anywhere in
`_resolve_channel_partition` shows up as a set mismatch, not only as a count."""


def _expected_channels() -> dict:
    # As design.yaml's neural.channels block (explicit index lists, never
    # a count): a synthetic copy for the
    # test, not a read of the real file: introspection_asserts never
    # reads design.yaml itself, the caller passes this in.
    return {
        "measuring_ids": list(_MEASURING_IDS),
        "reference_channels": [4],
        "ground_channels": [0, 7, 56, 63],
    }


def test_resolve_position_keys_success() -> None:
    tick = {
        "ball_state": {"x": 10.0, "y": 20.0, "expected_hit_pos_y": 15.0},
        "paddle_state": {"y": 5.0, "height": 60, "y_vel": 0.0},
        "game_state": "IN_PLAY",
        "stim_map": [],
    }
    resolved = _resolve_position_keys(tick)
    assert resolved == {
        "ball_y_key": "y",
        "paddle_y_raw_key": "y",
        "paddle_height_key": "height",
        "expected_hit_pos_key": "expected_hit_pos_y",
        "paddle_y_vel_key": "y_vel",
    }


def test_resolve_position_keys_real_key_y_px() -> None:
    """The shape of the CL1 Pong recordings: ball_state and paddle_state
    use "y_px", not the other candidates."""
    tick = {
        "ball_state": {
            "expected_hit_pos_y_px": 99.0,
            "x_px": 10.0,
            "x_vel_px_per_frame": 1.0,
            "y_px": 20.0,
            "y_vel_px_per_frame": 2.0,
        },
        "paddle_state": {
            "height_px": 225,
            "x_px": 5.0,
            "x_vel_px_per_frame": 0.0,
            "y_px": 5.0,
            "y_vel_px_per_frame": 0.0,
        },
        "game_state": "IN_PLAY",
        "stim_map": [],
    }
    resolved = _resolve_position_keys(tick)
    assert resolved == {
        "ball_y_key": "y_px",
        "paddle_y_raw_key": "y_px",
        "paddle_height_key": "height_px",
        "expected_hit_pos_key": "expected_hit_pos_y_px",
        "paddle_y_vel_key": "y_vel_px_per_frame",
    }


def test_resolve_position_keys_ambiguous_raises() -> None:
    # Two candidates present at once: must not silently pick one.
    tick = {
        "ball_state": {"y": 20.0, "pos_y": 20.0},
        "paddle_state": {"y": 5.0},
    }
    with pytest.raises(RuntimeError, match="ball_state"):
        _resolve_position_keys(tick)


def test_resolve_position_keys_missing_raises() -> None:
    tick = {
        "ball_state": {"x": 10.0},  # no y-like key at all
        "paddle_state": {"y": 5.0},
    }
    with pytest.raises(RuntimeError, match="ball_state"):
        _resolve_position_keys(tick)


def test_resolve_channel_partition_success() -> None:
    attrs = {
        "channel_count": 64,
        "application": {"layout": "common"},
    }
    partition = _resolve_channel_partition(attrs, expected_channels=_expected_channels())
    assert partition["reference"] == [4]
    assert partition["ground"] == [0, 7, 56, 63]
    assert len(partition["measuring"]) == 59
    assert set(partition["measuring"]) == set(range(64)) - {4, 0, 7, 56, 63}


def test_resolve_channel_partition_non_common_layout_raises() -> None:
    attrs = {
        "channel_count": 64,
        "application": {"layout": "custom"},
    }
    with pytest.raises(RuntimeError, match="layout"):
        _resolve_channel_partition(attrs, expected_channels=_expected_channels())


def test_resolve_channel_partition_missing_layout_raises() -> None:
    attrs = {
        "channel_count": 64,
        "application": {},
    }
    with pytest.raises(RuntimeError, match="layout"):
        _resolve_channel_partition(attrs, expected_channels=_expected_channels())


def test_resolve_channel_partition_wrong_measuring_count_raises() -> None:
    attrs = {
        "channel_count": 64,
        "application": {"layout": "common"},
    }
    mismatched_expected = {
        "measuring_ids": list(range(60)),  # wrong length and wrong IDs: actual is 59, not 0..59
        "reference_channels": [4],
        "ground_channels": [0, 7, 56, 63],
    }
    with pytest.raises(AssertionError, match="measuring_ids"):
        _resolve_channel_partition(attrs, expected_channels=mismatched_expected)


def test_resolve_channel_partition_wrong_measuring_ids_same_count_raises() -> None:
    """The failure mode of a list built from a count: a `measuring_ids` with the
    right length (59) but the wrong IDs (e.g. built from `range(59)`,
    which silently drops 59-62) must still be rejected. A bare length
    check would not catch this."""
    attrs = {
        "channel_count": 64,
        "application": {"layout": "common"},
    }
    range59_expected = {
        "measuring_ids": list(range(59)),  # 0..58: same length as the real 59, wrong identity
        "reference_channels": [4],
        "ground_channels": [0, 7, 56, 63],
    }
    with pytest.raises(AssertionError, match="measuring_ids"):
        _resolve_channel_partition(attrs, expected_channels=range59_expected)


def test_resolve_channel_partition_missing_measuring_ids_raises() -> None:
    attrs = {
        "channel_count": 64,
        "application": {"layout": "common"},
    }
    no_measuring_ids = {"reference_channels": [4], "ground_channels": [0, 7, 56, 63]}
    with pytest.raises(KeyError, match="measuring_ids"):
        _resolve_channel_partition(attrs, expected_channels=no_measuring_ids)


def test_resolve_channel_partition_overlapping_reference_and_ground_raises() -> None:
    attrs = {
        "channel_count": 64,
        "application": {"layout": "common"},
    }
    overlapping_expected = {
        "measuring_ids": list(_MEASURING_IDS),
        "reference_channels": [4],
        "ground_channels": [0, 4, 56, 63],  # 4 collides with reference_channels
    }
    with pytest.raises(AssertionError, match="overlap"):
        _resolve_channel_partition(attrs, expected_channels=overlapping_expected)


def test_resolve_channel_partition_out_of_range_index_raises() -> None:
    attrs = {
        "channel_count": 64,
        "application": {"layout": "common"},
    }
    out_of_range_expected = {
        "measuring_ids": list(_MEASURING_IDS),
        "reference_channels": [4],
        "ground_channels": [0, 7, 56, 64],  # 64 is out of range for channel_count=64
    }
    with pytest.raises(AssertionError, match="out-of-range"):
        _resolve_channel_partition(attrs, expected_channels=out_of_range_expected)


def test_resolve_channel_partition_missing_channel_lists_raises() -> None:
    attrs = {
        "channel_count": 64,
        "application": {"layout": "common"},
    }
    old_style_expected = {"measuring_ids": list(_MEASURING_IDS), "reference": 1, "ground_corners": 4}
    with pytest.raises(KeyError, match="reference_channels"):
        _resolve_channel_partition(attrs, expected_channels=old_style_expected)


def test_resolve_channel_partition_wrong_channel_count_raises() -> None:
    attrs = {
        "channel_count": 32,  # not 64
        "application": {"layout": "common"},
    }
    with pytest.raises(AssertionError, match="64"):
        _resolve_channel_partition(attrs, expected_channels=_expected_channels())


def test_resolve_execution_identity_root_attrs() -> None:
    attrs = {"physical_execution_id": "exec-1", "retry_of": None, "application": {}}
    resolved = _resolve_execution_identity(attrs)
    assert resolved == {
        "physical_execution_id": "exec-1",
        "retry_of": None,
        "provenance": "root_attrs",
    }


def test_resolve_execution_identity_application() -> None:
    attrs = {"application": {"physical_execution_id": "exec-2", "retry_of": "exec-1"}}
    resolved = _resolve_execution_identity(attrs)
    assert resolved == {
        "physical_execution_id": "exec-2",
        "retry_of": "exec-1",
        "provenance": "application",
    }


def test_resolve_execution_identity_absent_requires_registry() -> None:
    attrs = {"application": {}}
    resolved = _resolve_execution_identity(attrs)
    assert resolved == {
        "physical_execution_id": None,
        "retry_of": None,
        "provenance": "registry_required",
    }


def test_assert_timestamp_units_consistent() -> None:
    fs = 25_000.0
    duration_frames = 25_000 * 2_700  # 2700 s of frames
    attrs = {
        "sampling_frequency": fs,
        "duration_frames": duration_frames,
        "duration_seconds": duration_frames / fs,
    }
    result = _assert_timestamp_units(attrs)
    assert result["units"] == "frames_at_sampling_frequency"
    assert result["relative_error"] == pytest.approx(0.0, abs=1e-12)


def test_assert_timestamp_units_inconsistent_raises() -> None:
    attrs = {
        "sampling_frequency": 25_000.0,
        "duration_frames": 25_000 * 2_700,
        "duration_seconds": 1.0,  # wildly inconsistent with duration_frames/fs
    }
    with pytest.raises(AssertionError, match="Timestamp-unit"):
        _assert_timestamp_units(attrs)


# _assert_session_plan_coherent


def _attrs_with_session_plan(session_plan) -> dict:
    return {"application": {"config": {"session_plan": session_plan}}}


@pytest.mark.parametrize(
    ("session_index", "phase"),
    [(0, "G1"), (1, "REST"), (2, "G2")],
)
def test_assert_session_plan_coherent_success(session_index: int, phase: str) -> None:
    attrs = _attrs_with_session_plan(["game", "rest", "game"])
    result = _assert_session_plan_coherent(attrs, session_index=session_index, phase=phase)
    assert result == ["game", "rest", "game"]


def test_assert_session_plan_coherent_mismatch_raises() -> None:
    # session_index=1 (REST) but session_plan says "game" there.
    attrs = _attrs_with_session_plan(["game", "game", "game"])
    with pytest.raises(AssertionError, match="session_index"):
        _assert_session_plan_coherent(attrs, session_index=1, phase="REST")


def test_assert_session_plan_coherent_missing_raises() -> None:
    attrs = {"application": {"config": {}}}
    with pytest.raises(KeyError, match="session_plan"):
        _assert_session_plan_coherent(attrs, session_index=0, phase="G1")


def test_introspection_asserts_integration() -> None:
    """The four facts of introspection_asserts resolved together, from the
    raw material read_recording hands over (attrs and ticks_raw), as
    _process_one_file calls it."""
    fs = 25_000.0
    duration_frames = 25_000 * 2_700
    attrs = {
        "channel_count": 64,
        "sampling_frequency": fs,
        "duration_frames": duration_frames,
        "duration_seconds": duration_frames / fs,
        "physical_execution_id": "exec-1",
        "retry_of": None,
        "application": {"layout": "common"},
    }
    ticks_raw = [
        (0, {"ball_state": {"x": 1.0, "y": 2.0, "expected_hit_pos_y": 2.0}, "paddle_state": {"y": 3.0, "height": 10.0, "y_vel": 0.0}, "game_state": "IN_PLAY"}),
        (1, {"ball_state": {"x": 1.5, "y": 2.5, "expected_hit_pos_y": 2.5}, "paddle_state": {"y": 3.0, "height": 10.0, "y_vel": 0.0}, "game_state": "IN_PLAY"}),
    ]

    result = introspection_asserts(attrs, ticks_raw, expected_channels=_expected_channels())

    assert result["ball_y_key"] == "y"
    assert result["paddle_y_raw_key"] == "y"
    assert result["paddle_height_key"] == "height"
    assert result["expected_hit_pos_key"] == "expected_hit_pos_y"
    assert result["paddle_y_vel_key"] == "y_vel"
    assert result["channels"]["reference"] == [4]
    assert result["channels"]["ground"] == [0, 7, 56, 63]
    assert len(result["channels"]["measuring"]) == 59
    assert result["execution_identity"]["provenance"] == "root_attrs"
    assert result["timestamp_units"]["units"] == "frames_at_sampling_frequency"


def test_introspection_asserts_empty_ticks_raises() -> None:
    with pytest.raises(ValueError, match="ticks_raw is empty"):
        introspection_asserts({}, [], expected_channels=_expected_channels())


# _assert_ground_reference_silent


def test_assert_ground_reference_silent_passes_when_only_measuring_channels_fire() -> None:
    raw = RawEventTable(
        timestamp=np.array([0, 1, 2], dtype=np.int64),
        channel=np.array([10, 11, 12], dtype=np.uint8),
    )

    result = _assert_ground_reference_silent(raw, ground_channels=[0, 7, 56, 63], reference_channels=[4])

    assert result == {"ground_reference_zero_events_checked": True}


def test_assert_ground_reference_silent_raises_on_ground_event() -> None:
    """A non-zero event on a ground channel means the ground/reference
    partition in design.yaml is wrong for this file: this is the check
    that exposes a wrong mapping, so it raises."""
    raw = RawEventTable(
        timestamp=np.array([0, 1], dtype=np.int64),
        channel=np.array([0, 10], dtype=np.uint8),  # 0 = ground
    )

    with pytest.raises(AssertionError, match="Ground/reference"):
        _assert_ground_reference_silent(raw, ground_channels=[0, 7, 56, 63], reference_channels=[4])


def test_assert_ground_reference_silent_raises_on_reference_event() -> None:
    raw = RawEventTable(
        timestamp=np.array([0], dtype=np.int64),
        channel=np.array([4], dtype=np.uint8),  # 4 = reference
    )

    with pytest.raises(AssertionError, match="Ground/reference"):
        _assert_ground_reference_silent(raw, ground_channels=[0, 7, 56, 63], reference_channels=[4])


# _filter_measuring_events / _stim_event_timestamps


def _flat_timestamp_base(sampling_frequency: float, offset: int = 0) -> TimestampBase:
    """A `TimestampBase` with the same "relative, offset" classification
    on all four tables: a convenience for tests that only care about
    one table's arithmetic, not the per-table reconciliation itself
    (that is `test_resolve_timestamps_reconciles_each_table_independently`'s
    job)."""
    base = TableTimestampBase(classification="relative", offset=offset)
    return TimestampBase(
        sampling_frequency=sampling_frequency, spikes=base, stims=base, gamestate_index=base, motor_regions=base
    )


def test_filter_measuring_events_drops_ground_and_reference_and_converts_seconds() -> None:
    """events.parquet is spikes[channel ∉ ground ∪ reference]: channels
    outside the measuring set are dropped,
    the rest are converted to seconds via the given TimestampBase."""
    raw = RawEventTable(
        timestamp=np.array([0, 25_000, 50_000], dtype=np.int64),
        channel=np.array([4, 10, 0], dtype=np.uint8),  # reference, measuring, ground
    )
    timestamps = _flat_timestamp_base(25_000.0)

    result = _filter_measuring_events(raw, timestamps=timestamps, measuring_channels=[10])

    assert result == [(1.0, 10)]


def test_filter_measuring_events_applies_spikes_stims_offset() -> None:
    raw = RawEventTable(timestamp=np.array([0], dtype=np.int64), channel=np.array([10], dtype=np.uint8))
    timestamps = _flat_timestamp_base(1.0, offset=5)

    result = _filter_measuring_events(raw, timestamps=timestamps, measuring_channels=[10])

    assert result == [(5.0, 10)]


def test_stim_event_timestamps_collapses_multi_channel_command_to_one_row() -> None:
    """A command that stimulates several channels at the same timestamp is
    one stimulus: it collapses to a single row, and the rows are sorted."""
    raw = RawEventTable(
        timestamp=np.array([20, 0, 10, 0], dtype=np.int64),
        channel=np.array([1, 2, 3, 9], dtype=np.uint8),
    )
    timestamps = _flat_timestamp_base(10.0)

    result = _stim_event_timestamps(raw, timestamps=timestamps)

    assert result == [0.0, 1.0, 2.0]
