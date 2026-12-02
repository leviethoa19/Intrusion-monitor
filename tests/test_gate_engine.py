"""Gate scenarios: evidence, missing observations and zone-episode semantics."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gate_engine import GateEngine

INSIDE = [[0, 0], [10, 0], [10, 10], [0, 10]]
OUTSIDE = [[0, -10], [10, -10], [10, -1], [0, -1]]


def engine(**kw):
    return GateEngine(INSIDE, OUTSIDE, [[0, 0], [10, 0]], 10, **kw)


def row(tid=1, x=5, y=5):
    return {'track_id': tid, 'x1': x-1, 'x2': x+1, 'y2': y}


def update(e, i, rows, armed=True):
    return e.update(i, i/10, rows, armed)


def test_inside_only_requires_elapsed_time_and_observed_support():
    e = engine()
    events = []
    for i in range(21):
        _, new = update(e, i, [row()])
        if i < 20:
            assert not new
        events.extend(new)
    assert len(events) == 1 and events[0]['event_type'] == 'inside_presence_unknown_direction'
    assert events[0]['evidence'] == 'inside_only'


def test_sparse_observations_do_not_count_missing_time_as_support():
    e = engine()
    for i in range(21):
        assert not update(e, i, [row()] if i % 6 == 0 else [])[1]


def test_short_gaps_and_new_ids_do_not_duplicate_zone_alarm():
    e = engine()
    events = []
    for i in range(60):
        rows = [] if i % 7 == 3 else [row(1 if i < 24 else 5)]
        events.extend(update(e, i, rows)[1])
    assert len(events) == 1
    assert e.status == 'ALERT'


def test_long_gap_starts_new_episode():
    e = engine()
    events = []
    for i in range(65):
        rows = [] if 22 <= i < 32 else [row()]
        events.extend(update(e, i, rows)[1])
    assert len(events) == 2


def test_same_id_outside_to_inside_requires_two_observations_each_side():
    e = engine()
    assert not update(e, 0, [row(y=-2)])[1]
    assert not update(e, 1, [row(y=-2)])[1]
    assert not update(e, 2, [row()])[1]
    events = update(e, 3, [row()])[1]
    assert len(events) == 1 and events[0]['event_type'] == 'observed_entry'
    assert events[0]['entry_observed_seconds'] == .2


@pytest.mark.parametrize('case', ['new_id', 'long_gap', 'around_endpoint', 'only_one_outside'])
def test_insufficient_crossing_evidence_does_not_claim_entry(case):
    e = engine()
    for i in range(15):
        if i < 2:
            rows = [row(y=-2)] if case != 'only_one_outside' or i == 1 else []
        elif case == 'long_gap' and i < 12:
            rows = []
        else:
            rows = [row(2 if case == 'new_id' else 1, x=20 if case == 'around_endpoint' else 5)]
        events = update(e, i, rows)[1]
        assert all(v['event_type'] != 'observed_entry' for v in events)


def test_inside_to_outside_does_not_claim_entry():
    e = engine()
    for i in range(10):
        assert not update(e, i, [row(y=5 if i < 2 else -2)])[1]


def test_boundary_neutral_band_preserves_recent_outside_evidence():
    e = engine()
    for i, y in enumerate([-3, -2, -.5, 2, 3]):
        events = update(e, i, [row(y=y)])[1]
    assert len(events) == 1 and events[0]['event_type'] == 'observed_entry'


def test_old_outside_evidence_expires_even_with_neutral_observations():
    e = engine()
    for i in range(14):
        y = -2 if i < 2 else -.5 if i < 12 else 3
        assert not update(e, i, [row(y=y)])[1]


def test_disarmed_reset_does_not_inherit_previous_wait():
    e = engine()
    for i in range(20):
        update(e, i, [row()])
    assert not update(e, 20, [row()], False)[1]
    assert not update(e, 21, [row()])[1]
    for i in range(22, 41):
        assert not update(e, i, [row()])[1]
    assert len(update(e, 41, [row()])[1]) == 1


def test_multiple_people_are_one_episode_and_one_sample_per_frame():
    e = engine()
    for i in range(11):
        assert not update(e, i, [row(1), row(2)])[1]
    assert len(e.samples) == 11
    for i in range(11, 20):
        update(e, i, [row(1), row(2)])
    events = update(e, 20, [row(1), row(2)])[1]
    assert len(events) == 1 and events[0]['track_ids'] == '1;2'


def test_invalid_parameters_and_timestamps_are_rejected():
    with pytest.raises(ValueError):
        engine(min_observed_seconds=4)
    e = engine()
    with pytest.raises(ValueError):
        e.update(0, float('nan'), [], True)
    with pytest.raises(ValueError):
        e.update(1, 99, [], True)


def test_walk_past_parallel_to_gate_outside_never_alarms():
    e = engine()
    for i in range(60):
        x = 1 + (i % 16) / 2
        states, events = update(e, i, [row(x=x, y=-3)])
        assert states[1] == 'OUTSIDE' and not events


def test_one_inside_sample_followed_by_exit_is_not_an_entry_alarm():
    e = engine()
    for i, y in enumerate([-3, -2, 2, -2, -3]):
        assert not update(e, i, [row(y=y)])[1]


def test_fps16_support_uses_source_clock():
    e = GateEngine(INSIDE, OUTSIDE, [[0, 0], [10, 0]], 16)
    events = []
    for i in range(49):
        _, new = e.update(i, i/16, [row()] if i % 4 != 1 else [], True)
        events.extend(new)
    assert len(events) == 1
    assert events[0]['time_seconds'] == 2
    assert events[0]['observed_support_seconds'] == 25/16
