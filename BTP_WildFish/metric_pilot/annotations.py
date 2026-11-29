"""Load annotation geometry in the 224 × 224 model-input frame."""

import json
from dataclasses import dataclass

import cv2
import numpy as np
from matplotlib.path import Path

from pilot_common import IMAGE_SIZE, box_mask, file_digest, load_boxes


@dataclass
class Annotations:
    path: object
    target: str
    boxes: dict
    masks: dict
    outlines: dict
    rotated: dict


def polygon_vertices(values, *, rectangle=False):
    points = np.asarray(values, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("Each shape needs at least three (x, y) points.")
    margin = IMAGE_SIZE if rectangle else 0
    if not np.isfinite(points).all() or points.min() < -margin or points.max() > IMAGE_SIZE + margin:
        raise ValueError("Annotation coordinates are outside the allowed image range.")
    if rectangle:
        if len(points) != 4 or not cv2.isContourConvex(points):
            raise ValueError("The rotated rectangle needs four ordered corners.")
        sides = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(sides, axis=1)
        cosines = np.sum(sides * np.roll(sides, -1, axis=0), axis=1) / (lengths * np.roll(lengths, -1))
        if np.max(np.abs(cosines)) > 0.002:
            raise ValueError("Rotated rectangle corners must form right angles.")
    if abs(cv2.contourArea(points)) < 0.5:
        raise ValueError("Each shape must cover a visible area.")
    return points


def outline_mask(outlines):
    yy, xx = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE]
    centers = np.column_stack((xx.ravel() + 0.5, yy.ravel() + 0.5))
    mask = np.zeros(len(centers), dtype=bool)
    for outline in outlines:
        closed = Path(np.concatenate((outline, outline[:1])), closed=True)
        mask |= closed.contains_points(centers)
    return mask.reshape(IMAGE_SIZE, IMAGE_SIZE)


def enclosing_box(outline):
    lo = np.floor(outline.min(axis=0)).astype(int)
    hi = np.ceil(outline.max(axis=0)).astype(int)
    return tuple(np.concatenate((lo, hi)))


def load_annotations(run, samples, source=None):
    if source is not None and not source.is_file():
        raise ValueError(f"Missing {source}. Download annotations.json from the project's annotation page.")
    source = source or run / "annotations.json"
    if not source.is_file():
        if not (run / "annotations.csv").is_file():
            raise ValueError(f"Missing {source}. Open {run / 'annotate.html'}, trace every photo, "
                             "then rerun with --annotations pointing to the downloaded JSON.")
        boxes, target = load_boxes(run, samples)
        masks = {image_id: box_mask(group) for image_id, group in boxes.items()}
        return Annotations(run / "annotations.csv", target, boxes, masks, {}, {})

    data = json.loads(source.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("version") != 2
            or data.get("run_id") != file_digest(run / "sample.csv")):
        raise ValueError(f"{source} does not match this run. Export it from the annotation page for these photos.")
    entries = data.get("images")
    if not isinstance(entries, dict) or set(entries) != {sample.image_id for sample in samples}:
        raise ValueError("Annotate every selected photo before exporting.")
    target = data.get("target")
    if not isinstance(target, str) or not target.strip() or len(target) > 100:
        raise ValueError("Enter one annotation target of 1–100 characters for this run.")

    boxes, masks, outlines, rotated = {}, {}, {}, {}
    for image_id, shapes in entries.items():
        if not isinstance(shapes, list) or not shapes:
            raise ValueError(f"{image_id} needs at least one outline.")
        try:
            outlines[image_id] = [polygon_vertices(shape["outline"]) for shape in shapes]
            rotated[image_id] = [polygon_vertices(shape["rotated_box"], rectangle=True) for shape in shapes]
        except (TypeError, KeyError, ValueError) as error:
            raise ValueError(f"{image_id}: {error}") from error
        masks[image_id] = outline_mask(outlines[image_id])
        if not masks[image_id].any():
            raise ValueError(f"{image_id} has no pixel centers inside its outline.")
        boxes[image_id] = [enclosing_box(outline) for outline in outlines[image_id]]
    return Annotations(source, target.strip(), boxes, masks, outlines, rotated)
