"""Replay historical indoor toolbox sightings through the configured local perception entry point."""
import argparse
import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from go2_ov_replay import box_iou
from uav_agent.cli import _visual_skills


def samples(directory):
    for database in sorted(directory.glob('*/events.sqlite3')):
        best = {}
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            for payload, in db.execute("SELECT payload FROM events WHERE kind='survey_detection' ORDER BY seq"):
                row = json.loads(payload)
                shell, handle = (row['parts'].get(key) or {} for key in ('shell', 'handle'))
                colors = shell.get('value'), handle.get('value')
                if not shell.get('visible') or not handle.get('visible') or colors not in (
                        ('yellow', 'black'), ('yellow', 'blue'), ('orange', 'black')):
                    continue
                x1, y1, x2, y2 = row['box_1000']
                area = (x2-x1) * (y2-y1)
                if colors not in best or area > best[colors][0]:
                    best[colors] = area, row
        for colors, (_, row) in best.items():
            yield database.parent, '/'.join(colors), row


async def main(args):
    config = {'model_path': args.weights, 'device': args.device}
    if args.threshold is not None:
        config['threshold'] = args.threshold
    detector, _ = _visual_skills({'open_vocabulary': config})
    records = []
    for group in args.group:
        for episode, colors, row in samples(group):
            jpeg = (episode / 'observations' / (row['image'] + '.jpg')).read_bytes()
            if args.query:
                detector.queries[row['target']] = (row['target'] if args.query == 'requested' else args.query,)
                detector.custom_targets.add(row['target'])
            candidates = await detector.detect_image(row['target'], jpeg)
            checked = await detector.recognize_image(row['target'], jpeg)
            x1, y1, x2, y2 = row['box_1000']
            ref = x1, y1, x2-x1, y2-y1
            raw_iou = box_iou(candidates[0].box, ref) if candidates else 0
            checked_iou = box_iou(checked.box, ref) if checked.confirmed else 0
            records.append({'group': group.name, 'episode': episode.name, 'colors': colors,
                            'frame': row['image'], 'query': row['target'], 'reference_xyxy': row['box_1000'],
                            'raw_box': candidates[0].box if candidates else None, 'confirmed_box': checked.box,
                            'raw_iou': raw_iou, 'confirmed_iou': checked_iou, 'detail': checked.detail})
    args.output.write_text(json.dumps({'perception': detector.settings(), 'records': records}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', type=Path, nargs='+', required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--query', help='override the proposal phrase, or use requested for the full task phrase')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
