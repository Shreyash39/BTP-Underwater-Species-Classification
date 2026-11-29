"""Evaluate standard axis-aligned overlap and the rotated-box variant."""

import cv2
import numpy as np

from annotations import load_annotations
from pilot_common import METHODS, load_samples, map_path, read_map, run_cli, save_scores


IOU_CUTOFFS = (0.30, 0.50, 0.70)
THRESHOLDS = np.arange(100) / 100
PIXEL_CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)


def axis_iou(candidates, references):
    origins = candidates[:, None, :2]
    ends = origins + candidates[:, None, 2:]
    overlap = np.minimum(ends, references[None, :, 2:]) - np.maximum(origins, references[None, :, :2])
    intersection = np.prod(np.maximum(overlap, 0), axis=-1)
    reference_area = np.prod(references[:, 2:] - references[:, :2], axis=1)
    union = np.prod(candidates[:, 2:], axis=1)[:, None] + reference_area[None, :] - intersection
    return float(np.max(intersection / union))


def signed_polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0
    x, y = polygon.T
    return float((x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def clip_polygon(polygon, boundary):
    """Clip a polygon to the half-planes of a convex boundary."""
    vertices = np.asarray(polygon, dtype=np.float64)
    boundary = np.asarray(boundary, dtype=np.float64)
    orientation = np.sign(signed_polygon_area(boundary))
    if not orientation:
        return np.empty((0, 2), dtype=np.float64), 0.0
    for start, end in zip(boundary, np.roll(boundary, -1, axis=0)):
        edge_x, edge_y = end - start
        x, y = (vertices - start).T
        distances = orientation * (edge_x * y - edge_y * x)
        inside = distances >= 0
        if not inside.any():
            return np.empty((0, 2), dtype=np.float64), 0.0
        if inside.all():
            continue
        output = []
        for index, point in enumerate(vertices):
            previous = index - 1
            if inside[index] != inside[previous]:
                fraction = distances[previous] / (distances[previous] - distances[index])
                output.append(vertices[previous] + fraction * (point - vertices[previous]))
            if inside[index]:
                output.append(point)
        vertices = np.asarray(output)
    return vertices, abs(signed_polygon_area(vertices))


def rotated_iou(contours, bounding_boxes, references, frame):
    """Best IoU, with values below the smallest reported cutoff represented by zero."""
    areas = np.prod(bounding_boxes[:, 2:], axis=1)
    smallest_reference = min(ref_area for _, ref_area in references)
    best = 0.0
    for index in np.argsort(-areas):
        # The minimum-area rectangle cannot be larger than the horizontal
        # enclosing box. Skip candidates that cannot produce a reported hit.
        if areas[index] + 1e-5 < smallest_reference * max(IOU_CUTOFFS[0], best):
            break
        hull = cv2.convexHull(contours[index]).reshape(-1, 2).astype(np.float32)
        corners = (hull[:, None, :] + PIXEL_CORNERS).reshape(-1, 2)
        polygon = cv2.boxPoints(cv2.minAreaRect(corners))
        clipped, area = clip_polygon(polygon, frame)
        if area <= 0:
            continue
        for reference, ref_area in references:
            if min(area, ref_area) < max(area, ref_area) * max(best, IOU_CUTOFFS[0]) - 1e-5:
                continue
            # The clipped boxes can share a frame edge. Clip edge by edge
            # so collinear edges contribute no spurious intersection area.
            _, intersection = clip_polygon(clipped, reference)
            intersection = min(intersection, area, ref_area)
            overlap = intersection / (area + ref_area - intersection)
            best = max(best, overlap)
    return best


def box_ious(heat, boxes, rotated_boxes=(), thresholds=THRESHOLDS):
    references = np.asarray(boxes, dtype=int)
    height, width = heat.shape
    frame = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    rotated_refs = [clip_polygon(box, frame) for box in rotated_boxes]
    rotated_refs = [(poly, area) for poly, area in rotated_refs if area > 0]
    if rotated_boxes and len(rotated_refs) != len(rotated_boxes):
        raise ValueError("A slanted reference rectangle lies outside the image.")
    standard, rotated = np.zeros(len(thresholds)), np.zeros(len(thresholds))
    for index, threshold in enumerate(thresholds):
        foreground = (heat > threshold).astype(np.uint8)
        contours, _ = cv2.findContours(foreground, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        candidates = np.asarray([cv2.boundingRect(contour) for contour in contours])
        standard[index] = axis_iou(candidates, references)
        if rotated_refs:
            rotated[index] = rotated_iou(contours, candidates, rotated_refs, frame)
    return standard, rotated


def summarize_hits(by_threshold, per_image, summary, prefix=""):
    hit_key = prefix + "box_hits"
    score_key = prefix + "box_score"
    image_columns, summary_columns = [hit_key, score_key], []
    for row in per_image:
        row[hit_key] = 0
    for cutoff in IOU_CUTOFFS:
        label = str(round(cutoff * 100))
        hits = by_threshold >= cutoff
        accuracies = hits.mean(axis=0)
        best_index = int(np.argmax(accuracies))
        accuracy_field = prefix + f"accuracy_iou_{label}"
        threshold_field = prefix + f"heat_threshold_iou_{label}"
        hit_field = prefix + f"hit_iou_{label}"
        summary[accuracy_field] = float(accuracies[best_index])
        summary[threshold_field] = float(THRESHOLDS[best_index])
        summary_columns.extend((accuracy_field, threshold_field))
        image_columns.append(hit_field)
        for index, row in enumerate(per_image):
            row[hit_field] = int(hits[index, best_index])
            row[hit_key] += row[hit_field]
            if not prefix:
                row[f"observed_iou_{label}"] = float(by_threshold[index, best_index])
        if not prefix:
            image_columns.append(f"observed_iou_{label}")
    for row in per_image:
        row[score_key] = row[hit_key] / len(IOU_CUTOFFS)
    metric = "rotated_box_accuracy" if prefix else "maxboxacc_v2"
    summary[metric] = float(np.mean([row[score_key] for row in per_image]))
    return image_columns, [metric, *summary_columns]


def run(run_path, samples, annotations):
    per_image, summary = [], []
    for method in METHODS:
        scores = [box_ious(read_map(map_path(run_path, sample.image_id, method)),
                           annotations.boxes[sample.image_id], annotations.rotated.get(sample.image_id, ()))
                  for sample in samples]
        standard, rotated = (np.stack(group) for group in zip(*scores))
        report = dict(method=method, n_images=len(samples))
        image_rows = [dict(image_id=sample.image_id, method=method) for sample in samples]
        image_columns, summary_columns = summarize_hits(standard, image_rows, report)
        if annotations.rotated:
            rotated_image, rotated_summary = summarize_hits(rotated, image_rows, report, prefix="rotated_")
            image_columns.extend(rotated_image)
            summary_columns.extend(rotated_summary)
        per_image.extend(image_rows)
        summary.append(report)
    save_scores(run_path, "maxboxacc_v2", per_image, image_columns, summary, summary_columns)


def main(args):
    samples = load_samples(args.run)
    run(args.run, samples, load_annotations(args.run, samples))


if __name__ == "__main__":
    run_cli(__doc__, main)
