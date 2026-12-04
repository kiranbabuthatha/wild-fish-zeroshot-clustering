"""Detect and crop fish instances from unboxed SCHUFI and HODOR frames."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from fish_clustering.config import ThesisConfig, load_config, resolve_device
from fish_clustering.data.manifest import MANIFEST_COLUMNS, build_manifest

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for automated frame cropping."""
    parser = argparse.ArgumentParser(
        description="Crop fish bounding boxes from raw underwater frames."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to experiment YAML configuration file.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional dataset names to crop (defaults to config.data.datasets).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Optional flat directory of unboxed images to detect/crop as a dataset.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="hodor",
        help="Dataset label assigned when using --input-dir.",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("data/processed/hodor_cropped_manifest.csv"),
        help="Destination CSV manifest with detected bounding boxes.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Optional override for cropping.confidence_threshold.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="fish.",
        help="Zero-shot text prompt for Grounding DINO detection.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="IDEA-Research/grounding-dino-tiny",
        help="HuggingFace model ID for Grounding DINO.",
    )
    return parser.parse_args()


def _detect_boxes_grounding_dino(
    images: list[Image.Image],
    *,
    processor: Any,
    model: Any,
    device: str,
    prompt: str,
    threshold: float,
) -> list[list[tuple[float, float, float, float, float]]]:
    import torch

    inputs = processor(images=images, text=[prompt] * len(images), return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)

    target_sizes = [(im.height, im.width) for im in images]
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=threshold,
        text_threshold=threshold,
        target_sizes=target_sizes,
    )

    per_image_boxes: list[list[tuple[float, float, float, float, float]]] = []
    for im, res in zip(images, results):
        img_area = float(max(im.width * im.height, 1))
        kept: list[tuple[float, float, float, float, float]] = []
        boxes = res["boxes"].detach().cpu().tolist()
        scores = res["scores"].detach().cpu().tolist()
        for box, score in zip(boxes, scores):
            x1 = max(0.0, float(box[0]))
            y1 = max(0.0, float(box[1]))
            x2 = min(float(im.width), float(box[2]))
            y2 = min(float(im.height), float(box[3]))
            area_frac = ((x2 - x1) * (y2 - y1)) / img_area
            if x2 <= x1 or y2 <= y1 or area_frac < 0.002 or area_frac > 0.92:
                continue
            kept.append((x1, y1, x2, y2, float(score)))
        kept.sort(key=lambda item: item[4], reverse=True)
        per_image_boxes.append(kept)
    return per_image_boxes


def crop_manifest_frames(
    cfg: ThesisConfig,
    *,
    datasets: list[str] | None = None,
    input_dir: Path | None = None,
    dataset_name: str = "hodor",
    output_manifest: Path = Path("data/processed/hodor_cropped_manifest.csv"),
    confidence: float | None = None,
    prompt: str = "fish.",
    model_id: str = "IDEA-Research/grounding-dino-tiny",
) -> pd.DataFrame:
    """Run automated fish detection over unboxed frames and export a cropped manifest."""
    detector = cfg.cropping.detector
    if detector != "grounding_dino":
        raise ValueError(
            f"Unsupported detector {detector!r} in config; expected 'grounding_dino'."
        )

    threshold = cfg.cropping.confidence_threshold if confidence is None else float(confidence)
    if input_dir is not None:
        files = sorted(
            p
            for p in input_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        source_df = pd.DataFrame(
            [
                {
                    "image_id": f"{dataset_name}_{p.stem}",
                    "dataset": dataset_name,
                    "source_type": "wild",
                    "image_path": str(p.resolve()),
                    "mask_path": "",
                    "bbox_x1": None,
                    "bbox_y1": None,
                    "bbox_x2": None,
                    "bbox_y2": None,
                    "label_raw": p.parent.name,
                    "family": "",
                    "genus": "",
                    "species": "",
                    "is_species_level": False,
                    "video_id": p.stem.split("_frame_")[0] if "_frame_" in p.stem else p.stem,
                    "split": "",
                }
                for p in files
            ],
            columns=MANIFEST_COLUMNS,
        )
    else:
        target_sets = datasets or cfg.data.datasets
        source_df = build_manifest(cfg.data.raw_root, target_sets, skip_missing=True)

    if source_df.empty:
        raise ValueError("No source frames found to crop.")

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = resolve_device(cfg.experiment.device)
    LOGGER.info(
        "Loading %s on %s (threshold=%.2f, %d source frames)...",
        model_id,
        device,
        threshold,
        len(source_df),
    )
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()

    rows: list[dict[str, object]] = []
    frames_with_hits = 0
    batch_size = max(1, min(int(cfg.model.batch_size), 8))
    records = source_df.to_dict(orient="records")

    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        pil_batch: list[Image.Image] = []
        for rec in chunk:
            raw_p = Path(str(rec["image_path"]))
            full_p = raw_p if raw_p.is_file() else cfg.data.raw_root / raw_p
            with Image.open(full_p) as im:
                pil_batch.append(im.convert("RGB"))

        detected = _detect_boxes_grounding_dino(
            pil_batch,
            processor=processor,
            model=model,
            device=device,
            prompt=prompt,
            threshold=threshold,
        )
        for rec, boxes in zip(chunk, detected):
            if not boxes:
                continue
            frames_with_hits += 1
            for b_idx, (x1, y1, x2, y2, _score) in enumerate(boxes):
                row = dict(rec)
                row["image_id"] = f"{rec['image_id']}_det{b_idx}"
                row["bbox_x1"] = round(x1, 2)
                row["bbox_y1"] = round(y1, 2)
                row["bbox_x2"] = round(x2, 2)
                row["bbox_y2"] = round(y2, 2)
                rows.append(row)

    out_df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_manifest, index=False)
    LOGGER.info(
        "Cropped %d fish boxes from %d/%d frames -> %s",
        len(out_df),
        frames_with_hits,
        len(records),
        output_manifest,
    )
    return out_df


def main() -> None:
    """Entry point for automated fish detection and cropping."""
    args = parse_args()
    cfg = load_config(args.config)
    crop_manifest_frames(
        cfg,
        datasets=args.datasets,
        input_dir=args.input_dir,
        dataset_name=args.dataset_name,
        output_manifest=args.output_manifest,
        confidence=args.confidence,
        prompt=args.prompt,
        model_id=args.model_id,
    )


if __name__ == "__main__":
    main()
