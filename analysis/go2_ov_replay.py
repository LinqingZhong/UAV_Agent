"""Replay text-conditioned detection on Go2 and OWL-01 with a Go2-calibrated threshold."""
import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path


SCORE_FLOOR = 0.01
BOX_FIELDS = ("x1", "y1", "x2", "y2")
PRED_FIELDS = ("frame_id", "score", *BOX_FIELDS, "latency_ms")
OWL01_QUERIES = {
    "red_box": "a red box", "green_box": "a green box", "yellow_box": "a yellow box", "blue_box": "a blue box",
    "drone": "a small quadcopter drone", "green_tree": "a green artificial tree with green foliage",
    "red_tree": "an artificial tree with red foliage", "road_sign": "a road sign",
}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_detector(weights, device_name):
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    device = torch.device(device_name)
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True, use_fast=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        weights, local_files_only=True
    ).to(device).eval()
    family = model.config.model_type
    if family not in {"owlv2", "grounding-dino"}:
        raise ValueError(f"Unsupported model_type {family}")

    @torch.inference_mode()
    def predict(image_path, query):
        sync()
        started = time.perf_counter()
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        prompt = [[query]] if family == "owlv2" else query.lower().rstrip(".") + "."
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
        output = model(**inputs)
        options = {"input_ids": inputs["input_ids"]} if family == "grounding-dino" else {}
        result = processor.post_process_grounded_object_detection(
            output, threshold=SCORE_FLOOR, target_sizes=[(image.height, image.width)], **options
        )[0]
        best_score, best_box = 0.0, ("",) * 4
        for score, box in zip(result["scores"].tolist(), result["boxes"].tolist()):
            if not math.isfinite(score) or not all(map(math.isfinite, box)):
                raise ValueError(f"Nonfinite detection for {image_path}")
            if score <= best_score:
                continue
            clipped = [min(max(value, 0.0), limit) for value, limit in zip(box, image.size * 2)]
            if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                best_score, best_box = score, clipped
        sync()
        return best_score, best_box, (time.perf_counter() - started) * 1000

    return predict, {
        "family": family, "weights": str(weights.resolve()), "python": platform.python_version(),
        "torch": str(torch.__version__), "transformers": transformers.__version__, "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        "dtype": str(next(model.parameters()).dtype), "score_floor": SCORE_FLOOR,
    }


def infer(args):
    predict, manifest = load_detector(args.weights, args.device)
    main = rows(args.data / "queries.csv")
    extras = defaultdict(list)
    for row in rows(args.data / "extra_objects.csv"):
        extras[row["extra_target"]].append(row)
    args.out.mkdir(parents=True, exist_ok=False)
    for _ in range(3):
        predict(args.data / main[0]["path"], main[0]["query_en"])
    for filename, queries in [("predictions", main), *(("extra_" + key, group) for key, group in sorted(extras.items()))]:
        with (args.out / (filename + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(PRED_FIELDS)
            for row in queries:
                score, box, elapsed = predict(args.data / row["path"], row["query_en"])
                writer.writerow((row["frame_id"], score, *box, round(elapsed, 3)))
    manifest.update({
        "primary_queries": len(main), "extra_queries": sum(map(len, extras.values())),
        "data_manifest_sha256": hashlib.sha256((args.data / "SHA256SUMS.txt").read_bytes()).hexdigest(),
    })
    (args.out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def metrics(group, detected):
    positives = [row for row in group if row["visibility"] == "present"]
    negatives = [row for row in group if row["visibility"] == "absent"]
    false_positives = [row for row in negatives if detected(row)]
    true_count = sum(detected(row) for row in positives)
    false_count = len(false_positives)
    return {
        "tp": true_count, "fp": false_count, "fn": len(positives) - true_count,
        "tn": len(negatives) - false_count,
        "precision": true_count / (true_count + false_count) if true_count + false_count else None,
        "recall": true_count / len(positives) if positives else None,
        "fpr": false_count / len(negatives) if negatives else None,
        "tasks_with_fp": len({row["task_id"] for row in false_positives}),
        "tasks_with_negatives": len({row["task_id"] for row in negatives}),
        "fp_ids": [row["frame_id"] for row in false_positives],
        "fn_ids": [row["frame_id"] for row in positives if not detected(row)],
    }


def report(args):
    frames = rows(args.data / "frames.csv")
    predictions = rows(args.predictions)
    scores = {row["frame_id"]: float(row["score"]) for row in predictions}
    if (len(scores) != len(predictions) or scores.keys() != {row["frame_id"] for row in frames}
            or any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores.values())):
        raise ValueError("Expected one valid score per primary frame, including frames without detections")
    tree_tasks = sorted({row["task_id"] for row in frames if row["target"] == "green_tree"},
                        key=lambda task: hashlib.sha256(task.encode()).hexdigest())
    calibration = set(tree_tasks[::3])
    eligible = [row for row in frames if row["visibility"] in {"absent", "present"}]
    paired_positive = [row for row in eligible if row["task_id"] in calibration
                       and row["visibility"] == "present" and row["old_decision"] in {"yes", "no"}]
    required = sum(row["old_decision"] == "yes" for row in paired_positive)
    if not required:
        raise ValueError("No historical positives to set the calibration operating point")
    ordered = sorted((scores[row["frame_id"]] for row in paired_positive), reverse=True)
    threshold = max(SCORE_FLOOR, ordered[required - 1])
    evaluation = [row for row in eligible if row["task_id"] not in calibration]
    paired = [row for row in evaluation if row["old_decision"] in {"yes", "no"}]

    def detected(row):
        return scores[row["frame_id"]] >= threshold

    groups = {"all": evaluation, "paired": paired}
    for key in ("target", "source", "label_source"):
        for value in sorted({row[key] for row in evaluation}):
            groups[value] = [row for row in evaluation if row[key] == value]
    manual_replay = {row["frame_id"]: row for row in rows(args.data / "historical_pairs.csv")}
    red_manual = [row for row in evaluation if row["frame_id"] in manual_replay
                  and row["target"] == "red_block" and row["visibility"] == "absent"]
    groups["manual_red_negatives"] = red_manual
    output = {
        "calibration_tasks": sorted(calibration), "calibration_paired_positives": len(paired_positive),
        "calibration_required_hits": required, "calibration_achieved_hits": sum(map(detected, paired_positive)),
        "threshold": threshold, "heldout": {name: metrics(group, detected) for name, group in groups.items()},
        "heldout_old_paired": metrics(paired, lambda row: row["old_decision"] == "yes"),
        "manual_red_old_first_then_final": [
            sum(manual_replay[row["frame_id"]]["InternVL 回答"].split("/")[index].strip() == "Yes"
                for row in red_manual) for index in (0, -1)
        ],
    }
    if predictions and "latency_ms" in predictions[0]:
        elapsed = sorted(float(row["latency_ms"]) for row in predictions)
        output["primary_latency_ms"] = {"p50": statistics.median(elapsed),
                                        "p95": elapsed[math.ceil(0.95 * len(elapsed)) - 1]}
    print(json.dumps(output, indent=2, ensure_ascii=False))


def box_iou(box, reference):
    left, top, right, bottom = box
    ref_left, ref_top, width, height = reference
    inter = (max(0, min(right, ref_left + width) - max(left, ref_left))
             * max(0, min(bottom, ref_top + height) - max(top, ref_top)))
    return inter / ((right - left) * (bottom - top) + width * height - inter)


def owl01(args):
    run = json.loads((args.go2_run / "run.json").read_text())
    threshold = json.loads((args.go2_run / "report.json").read_text())["threshold"]
    if not SCORE_FLOOR <= threshold <= 1:
        raise ValueError("Invalid Go2 threshold")
    annotations = (args.data / "annotations/instances_val.json").read_bytes()
    coco = json.loads(annotations)
    names = {category["id"]: category["name"] for category in coco["categories"]}
    if set(names.values()) != set(OWL01_QUERIES):
        raise ValueError("Unexpected OWL-01 categories")
    references = defaultdict(lambda: defaultdict(list))
    for item in coco["annotations"]:
        references[item["image_id"]][names[item["category_id"]]].append(item["bbox"])
    videos = {row["image"]: row["source_video"] for row in rows(args.data / "images.csv") if row["split"] == "val"}
    predict, manifest = load_detector(Path(run["weights"]), args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    for _ in range(3):
        predict(args.data / coco["images"][0]["file_name"], OWL01_QUERIES["red_box"])
    groups = defaultdict(list)
    elapsed_ms = []
    tree_overlap_ids = []
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("class_name", *PRED_FIELDS))
        for image in coco["images"]:
            filename = image["file_name"]
            truth = references[image["id"]]
            for target, query in OWL01_QUERIES.items():
                score, box, elapsed = predict(args.data / filename, query)
                writer.writerow((target, filename, score, *box, round(elapsed, 3)))
                elapsed_ms.append(elapsed)
                hit = score >= threshold
                ref_boxes = truth.get(target, [])
                row = {"frame_id": filename, "task_id": videos[filename], "hit": hit,
                       "visibility": "present" if ref_boxes else "absent",
                       "localized": hit and any(box_iou(box, ref) >= 0.5 for ref in ref_boxes)}
                groups[target].append(row)
                if target == "red_box" and not ref_boxes and truth.get("red_tree"):
                    groups["red_tree_without_red_box"].append(row)
                    if hit and any(box_iou(box, ref) >= 0.5 for ref in truth["red_tree"]):
                        tree_overlap_ids.append(filename)
    scores = {}
    for name, group in groups.items():
        result = metrics(group, lambda row: row["hit"])
        positives = result["tp"] + result["fn"]
        localized = sum(row["localized"] for row in group)
        scores[name] = dict(result, localized_positive_images=localized,
                            top1_localized_recall_iou50=localized / positives if positives else None)
    summary = {"threshold": threshold, "split": "val", "classes": scores, "red_box_fp_on_red_tree_iou50": tree_overlap_ids,
               "images": len(coco["images"]), "queries": len(elapsed_ms), "annotations": len(coco["annotations"]),
               "latency_ms_per_query": {"p50": statistics.median(elapsed_ms),
                                        "p95": sorted(elapsed_ms)[math.ceil(0.95 * len(elapsed_ms)) - 1]}}
    (args.out / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    manifest.update(prompts=OWL01_QUERIES, go2_run=str(args.go2_run.resolve()),
                    annotations_sha256=hashlib.sha256(annotations).hexdigest())
    (args.out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("infer", help="Predict every primary and supplemental query with local weights")
    run.add_argument("--data", type=Path, required=True, help="Extracted dataset directory")
    run.add_argument("--weights", type=Path, required=True, help="Local Hugging Face checkpoint directory")
    run.add_argument("--out", type=Path, required=True, help="New output directory")
    run.add_argument("--device", default="cuda:0")
    evaluate = sub.add_parser("report", help="Choose a threshold on green-tree calibration tasks and evaluate held-out tasks")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    second = sub.add_parser("owl01", help="Replay OWL-01 validation frames at the corresponding frozen Go2 threshold")
    second.add_argument("--data", type=Path, required=True, help="Extracted OWL01_vision_debug directory")
    second.add_argument("--go2-run", type=Path, required=True, help="Go2 model directory containing run.json and report.json")
    second.add_argument("--out", type=Path, required=True, help="New output directory")
    second.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    {"infer": infer, "report": report, "owl01": owl01}[args.command](args)


if __name__ == "__main__":
    main()
