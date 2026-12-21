"""Calibrate an object query on OWL-01 training videos, then score the disjoint validation videos."""
import argparse
import csv
import json
import math
from pathlib import Path

from go2_ov_replay import OWL01_QUERIES, SCORE_FLOOR, load_detector, metrics, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('weights', 'owl-data', 'go2-data', 'go2-predictions', 'out'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--target', choices=('red_block', 'road_sign'), default='red_block')
    args = parser.parse_args()
    targets = rows(args.go2_data / 'targets.csv')
    is_red = args.target == 'red_block'
    query = next(row['query_en'] for row in targets if row['target'] == 'red_block') if is_red else OWL01_QUERIES['road_sign']
    category_name = 'red_box' if is_red else args.target
    videos = {row['image']: row['source_video'] for row in rows(args.owl_data / 'images.csv')}
    predict, manifest = load_detector(args.weights, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    splits = {}
    with (args.out / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('split', 'frame_id', 'score', 'x1', 'y1', 'x2', 'y2'))
        for split in ('train', 'val'):
            labels = json.loads((args.owl_data / f'annotations/instances_{split}.json').read_text())
            category = next(item['id'] for item in labels['categories'] if item['name'] == category_name)
            positives = {item['image_id'] for item in labels['annotations'] if item['category_id'] == category}
            group = []
            for image in labels['images']:
                filename = image['file_name']
                score, box, _ = predict(args.owl_data / filename, query)
                writer.writerow((split, filename, score, *box))
                group.append({'frame_id': filename, 'task_id': videos[filename], 'score': score,
                              'visibility': 'present' if image['id'] in positives else 'absent'})
            splits[split] = group
    positive_scores = sorted((row['score'] for row in splits['train'] if row['visibility'] == 'present'), reverse=True)
    threshold = max(SCORE_FLOOR, positive_scores[math.ceil(0.9 * len(positive_scores)) - 1])
    if is_red:
        scores = {row['frame_id']: float(row['score']) for row in rows(args.go2_predictions)}
        splits['go2_red'] = [dict(row, score=scores[row['frame_id']]) for row in rows(args.go2_data / 'frames.csv')
                             if row['target'] == 'red_block' and row['visibility'] in ('present', 'absent')]
        splits['go2_manual_red'] = [row for row in splits['go2_red'] if row['label_source'] == 'historical_manual']
    result = {key: metrics(group, lambda row: row['score'] >= threshold) for key, group in splits.items()}
    (args.out / 'report.json').write_text(json.dumps(dict(manifest, threshold=threshold, query=query, splits=result),
                                                    indent=2) + '\n')


if __name__ == '__main__':
    main()
