"""End-to-end replay: cached tracks, gate selection and original-video time."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np


def test_replay_gate_records_original_source_time(tmp_path):
    source = tmp_path / 'sample.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    assert writer.isOpened()
    for _ in range(30):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    tracking = tmp_path / 'tracking'
    tracking.mkdir()
    (tracking / 'summary.json').write_text(json.dumps({
        'source': str(source), 'source_fps': 10, 'frames_processed': 30}))
    with (tracking / 'tracks.csv').open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=['frame_index', 'track_id', 'x1', 'y1', 'x2', 'y2'])
        w.writeheader()
        for i in range(30):
            w.writerow({'frame_index': i, 'track_id': 1, 'x1': 20, 'y1': 5, 'x2': 40, 'y2': 35})
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({
        'engine': 'gate', 'zone_normalized': [[.2,.2],[.9,.2],[.9,.9],[.2,.9]],
        'outside_zone_normalized': [[0,0],[.1,0],[.1,1],[0,1]],
        'boundary_normalized': [[.15,0],[.15,1]],
        'confirm_seconds': 2, 'window_seconds': 3, 'min_observed_seconds': 1.2,
        'max_gap_seconds': .75, 'armed_schedule': [{'time_seconds': 0, 'armed': True}]}))
    script = Path(__file__).resolve().parents[1] / 'src' / 'replay_intrusion.py'
    result = subprocess.run([
        sys.executable, '-B', str(script), '--source', str(source), '--tracking-run', str(tracking),
        '--config', str(config), '--mode', 'armed', '--output-root', str(tmp_path / 'outputs'),
        '--run-name', 'test', '--source-time-offset-seconds', '60'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    out = tmp_path / 'outputs' / 'test'
    with (out / 'events.csv').open() as handle:
        events = list(csv.DictReader(handle))
    assert len(events) == 1
    assert events[0]['event_type'] == 'inside_presence_unknown_direction'
    assert float(events[0]['time_seconds']) == 2
    assert float(events[0]['source_time_seconds']) == 62
    assert (out / events[0]['snapshot']).is_file()
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['complete'] and summary['engine'] == 'gate'
    assert summary['source_time_offset_seconds'] == 60
