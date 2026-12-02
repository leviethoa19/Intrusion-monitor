"""Verify frame offsets, provenance and rejection of unsafe output reuse."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'src' / 'prepare_video_clip.py'


def source_video(tmp_path):
    source = tmp_path / 'source.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    assert writer.isOpened()
    for value in range(10):
        writer.write(np.full((48, 64, 3), value * 20, dtype=np.uint8))
    writer.release()
    return source


def command(source, dest, crop=('8', '4', '40', '30')):
    return [sys.executable, '-B', str(SCRIPT), '--source', str(source), '--output-dir', str(dest),
            '--crop', *crop, '--start-seconds', '0.2', '--duration-seconds', '0.4']


def test_exact_frame_interval_preserves_original_and_refuses_overwrite(tmp_path):
    source = source_video(tmp_path)
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    dest = tmp_path / 'prepared'
    result = subprocess.run(command(source, dest), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((dest / 'manifest.json').read_text())
    assert manifest['start_frame'] == 2 and manifest['end_frame_exclusive'] == 6
    assert manifest['frames_written_and_decoded'] == 4
    assert manifest['source_sha256'] == original_hash
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash
    cap = cv2.VideoCapture(str(dest / 'clip.mp4'))
    ok, first = cap.read()
    cap.release()
    assert ok and first.shape[:2] == (30, 40)
    assert first.mean() == pytest.approx(40, abs=8)
    before = (dest / 'clip.mp4').read_bytes()
    repeated = subprocess.run(command(source, dest), capture_output=True)
    assert repeated.returncode != 0
    assert (dest / 'clip.mp4').read_bytes() == before


@pytest.mark.parametrize('crop', [('0', '0', '65', '48'), ('0', '0', '41', '30')])
def test_invalid_geometry_creates_no_output(tmp_path, crop):
    source = source_video(tmp_path)
    dest = tmp_path / 'invalid'
    result = subprocess.run(command(source, dest, crop), capture_output=True)
    assert result.returncode != 0 and not dest.exists()
