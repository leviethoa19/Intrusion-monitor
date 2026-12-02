"""Gate evidence and zone-episode alerts; track IDs are not identities."""

from collections import deque
import math

from intrusion_engine import IntrusionEngine, inside_polygon


def crosses_segment(a, b, c, d):
    def cross(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0


class GateEngine:
    """One alarm per zone episode, not one alarm per person or entry."""

    def __init__(self, polygon, outside_polygon, boundary, fps, confirm_seconds=2,
                 window_seconds=3, min_observed_seconds=1.2, max_gap_seconds=.75):
        # Reuse polygon validation, without changing the old baseline engine.
        IntrusionEngine(polygon, confirm_seconds)
        IntrusionEngine(outside_polygon, confirm_seconds)
        values = [fps, confirm_seconds, window_seconds, min_observed_seconds, max_gap_seconds]
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError('Gate timing and FPS must be finite and positive')
        if window_seconds < confirm_seconds or min_observed_seconds > window_seconds:
            raise ValueError('Window must cover confirmation and required observation time')
        if len(boundary) != 2 or any(len(p) != 2 or not all(math.isfinite(x) for x in p) for p in boundary):
            raise ValueError('Boundary needs two finite 2D endpoints')
        if boundary[0] == boundary[1]:
            raise ValueError('Boundary endpoints must differ')
        self.polygon, self.outside_polygon, self.boundary = polygon, outside_polygon, boundary
        self.fps, self.confirm_seconds, self.window_seconds = fps, confirm_seconds, window_seconds
        self.min_observed_seconds, self.max_gap_seconds = min_observed_seconds, max_gap_seconds
        self.last_frame, self.last_time, self.event_count = -1, -1., 0
        self.reset()

    def reset(self):
        self.since = self.last_inside = None
        self.samples = deque()
        self.ids = set()
        self.alerted = False
        self.histories = {}
        self.entry_id = None
        self.entry_time = None
        self.status = 'CLEAR'

    def update(self, frame_index, time_seconds, rows, armed):
        if not math.isfinite(time_seconds) or time_seconds < 0:
            raise ValueError('Invalid time')
        if frame_index <= self.last_frame or time_seconds <= self.last_time:
            raise ValueError('Frames/time must increase')
        if abs(time_seconds - frame_index / self.fps) > 1e-5:
            raise ValueError('Time must match source frame/FPS')
        if frame_index != self.last_frame + 1 or not armed:
            self.reset()
        self.last_frame, self.last_time = frame_index, time_seconds
        ids = [int(r['track_id']) for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate track ID in one frame')
        if not armed:
            self.status = 'DISARMED'
            return {i: 'DISARMED' for i in ids}, []
        if self.last_inside is not None and time_seconds - self.last_inside > self.max_gap_seconds + 1e-9:
            self.reset()
        states, inside_ids = {}, []
        for row in rows:
            tid = int(row['track_id'])
            point = ((float(row['x1']) + float(row['x2'])) / 2, float(row['y2']))
            inside = inside_polygon(point, self.polygon)
            outside = inside_polygon(point, self.outside_polygon)
            if inside and outside:
                raise ValueError('Observation belongs to both inside and outside zones')
            old = self.histories.get(tid)
            if old and time_seconds - old['time'] > self.max_gap_seconds + 1e-9:
                old = None
            if inside:
                inside_ids.append(tid)
            inside_count = ((old.get('inside_count', 0) if old else 0) + 1) if inside else 0
            crossing_time = old.get('crossing_time') if old and inside else None
            if (inside and old and old['outside_count'] >= 2 and
                time_seconds - old['outside_time'] <= self.max_gap_seconds + 1e-9 and
                crosses_segment(old['outside_point'], point, *self.boundary)):
                crossing_time = time_seconds
            if inside_count >= 2 and crossing_time is not None and self.entry_id is None:
                self.entry_id, self.entry_time = tid, crossing_time
            count = ((old['outside_count'] if old else 0) + 1) if outside else (
                old['outside_count'] if old and not inside else 0)
            self.histories[tid] = {'point': point, 'time': time_seconds, 'outside_count': count,
                                   'inside_count': inside_count, 'crossing_time': crossing_time,
                                   'outside_point': point if outside else old.get('outside_point') if old else None,
                                   'outside_time': time_seconds if outside else old.get('outside_time', -math.inf) if old else -math.inf}
            states[tid] = 'PENDING' if inside else 'OUTSIDE' if outside else 'UNKNOWN'
        self.histories = {k: v for k, v in self.histories.items()
                          if time_seconds - v['time'] <= self.max_gap_seconds + 1e-9}
        while self.samples and time_seconds - self.samples[0] >= self.window_seconds - 1e-9:
            self.samples.popleft()
        events = []
        if inside_ids:
            if self.since is None:
                self.since = time_seconds
            self.last_inside = time_seconds
            self.samples.append(time_seconds)  # One sample per frame, regardless of number of people.
            self.ids.update(inside_ids)
            observed_seconds = len(self.samples) / self.fps
            entry_ready = self.entry_id is not None
            presence_ready = (time_seconds - self.since + 1e-9 >= self.confirm_seconds and
                              observed_seconds + 1e-9 >= self.min_observed_seconds)
            if not self.alerted and (entry_ready or presence_ready):
                self.alerted = True
                self.event_count += 1
                events.append({
                    'event_id': self.event_count, 'frame_index': frame_index,
                    'time_seconds': round(time_seconds, 6),
                    'track_id': self.entry_id if entry_ready else inside_ids[0],
                    'track_ids': ';'.join(str(i) for i in sorted(self.ids)),
                    'event_type': 'observed_entry' if entry_ready else 'inside_presence_unknown_direction',
                    'zone_entered_seconds': round(self.since, 6),
                    'observed_duration_seconds': round(time_seconds - self.since, 6),
                    'observed_support_seconds': round(observed_seconds, 6),
                    'evidence': 'same_id_outside_to_inside_across_segment' if entry_ready else 'inside_only',
                    'entry_observed_seconds': self.entry_time if entry_ready else '',
                    'event_unit': 'zone_episode',
                })
            for tid in inside_ids:
                states[tid] = 'ALERT' if self.alerted else 'PENDING'
        self.status = ('ALERT' if self.alerted else 'PENDING') if self.since is not None else 'CLEAR'
        return states, events
