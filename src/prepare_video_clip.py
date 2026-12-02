"""Create a cropped local experiment clip, preserving source time and provenance."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output-dir', required=True, help='New directory; existing directories are rejected')
    parser.add_argument('--crop', nargs=4, type=int, required=True, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'))
    parser.add_argument('--start-seconds', type=float, default=0)
    parser.add_argument('--duration-seconds', type=float, required=True)
    args = parser.parse_args()
    source = Path(args.source).resolve()
    if not source.is_file():
        parser.error('Local source does not exist')
    if not math.isfinite(args.start_seconds) or args.start_seconds < 0:
        parser.error('start-seconds must be finite and nonnegative')
    if not math.isfinite(args.duration_seconds) or args.duration_seconds <= 0:
        parser.error('duration-seconds must be finite and positive')
    cap = cv2.VideoCapture(str(source))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(3)), int(cap.get(4))
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or total <= 0:
            parser.error('Cannot read source metadata')
        x, y, w, h = args.crop
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            parser.error('Crop must be inside the source image')
        # mp4v may truncate odd dimensions silently; reject rather than change geometry.
        if w % 2 or h % 2:
            parser.error('Crop width and height must be even for mp4v')
        start = round(args.start_seconds * fps)
        count = round(args.duration_seconds * fps)
        if count < 1 or start >= total or start + count > total:
            parser.error('Requested frame interval must fit inside the source')
        output = Path(args.output_dir).resolve()
        if output == source.parent or source.is_relative_to(output):
            parser.error('Output directory must not contain the original source')
        output.mkdir(parents=True, exist_ok=False)
        video = output / 'clip.mp4'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError('Cannot open output writer')
        try:
            # Sequential decoding gives an exact frame offset, including non-keyframes.
            for _ in range(start):
                if not cap.grab():
                    raise RuntimeError('Source ended before requested start')
            for index in range(count):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f'Source ended at clip frame {index}; incomplete output')
                cropped = frame[y:y + h, x:x + w]
                writer.write(cropped)
                if index == 0:
                    if not cv2.imwrite(str(output / 'first_frame.jpg'), cropped):
                        raise RuntimeError('Cannot save reference frame')
        finally:
            writer.release()
    finally:
        cap.release()
    check = cv2.VideoCapture(str(video))
    try:
        decoded = 0
        while True:
            ok, frame = check.read()
            if not ok:
                break
            if frame.shape[:2] != (h, w):
                raise RuntimeError('Output dimensions differ from requested crop')
            decoded += 1
        if decoded != count or abs(check.get(cv2.CAP_PROP_FPS) - fps) > 1e-6:
            raise RuntimeError('Output frame count/FPS verification failed')
    finally:
        check.release()
    manifest = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_size': [width, height], 'source_fps': fps, 'source_frames': total,
        'crop_xywh': [x, y, w, h], 'output': str(video),
        'output_sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
        'start_frame': start, 'end_frame_exclusive': start + count,
        'frames_written_and_decoded': count, 'duration_seconds': count / fps,
        'source_time_offset_seconds': start / fps,
        'coordinate_mapping': 'source_x = clip_x + crop_x; source_y = clip_y + crop_y',
        'note': 'No resizing or frame skipping. mp4v re-encoding, no audio. '
                'Container FPS is not proof of unique camera frames or original capture timing. '
                'Online source URL, permission and event ground truth remain to be documented.',
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Prepared and verified {count} frames at {fps} FPS, {w}x{h}: {video}')


if __name__ == '__main__':
    main()
