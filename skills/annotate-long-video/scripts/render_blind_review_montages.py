#!/usr/bin/env python3
"""Render per-candidate montages from an answer-free blind-review queue."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            yield value


def labeled_image(path: Path, label: str, width: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    scale = width / image.shape[1]
    resized = cv2.resize(
        image,
        (width, max(1, int(round(image.shape[0] * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((resized.shape[0] + 44, width, 3), 22, dtype=np.uint8)
    canvas[44:, :] = resized
    cv2.putText(
        canvas,
        label,
        (10, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def make_montage(images: list[np.ndarray], columns: int) -> np.ndarray:
    rows = math.ceil(len(images) / columns)
    cell_height = max(image.shape[0] for image in images)
    cell_width = max(image.shape[1] for image in images)
    output = np.full((rows * cell_height, columns * cell_width, 3), 16, dtype=np.uint8)
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        y = row * cell_height
        x = column * cell_width
        output[y : y + image.shape[0], x : x + image.shape[1]] = image
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--artifact-width", type=int, default=960)
    parser.add_argument("--columns", type=int, default=2)
    args = parser.parse_args()

    queue = list(iter_jsonl(args.queue.resolve()))
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in queue:
        images = []
        for evidence in item["evidence"]:
            index = int(evidence["artifact_index"])
            start = evidence.get("extracted_start_sec")
            end = evidence.get("extracted_end_sec")
            label = f"Artifact {index} | {start:.3f}-{end:.3f}s"
            images.append(
                labeled_image(
                    Path(evidence["artifact_path"]), label, args.artifact_width
                )
            )
        montage = make_montage(images, max(1, args.columns))
        path = output_dir / f"{item['candidate_id']}.jpg"
        if not cv2.imwrite(str(path), montage, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise RuntimeError(f"Could not write montage: {path}")
    print(json.dumps({"queue_items": len(queue), "montages": len(queue)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
