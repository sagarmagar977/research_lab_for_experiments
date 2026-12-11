"""
Single-frame artifact cache for crop-free, grouping-independent L2 & L3 extraction.

Computes RapidOCR + OpenCV visual stats + compact 64x36 thumbnails once per frame
and persists to:
  sessions/<session>/annotations/frame_cache_meta.json
  sessions/<session>/annotations/frame_cache.npz
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from modules.l2.keyframe_selector import get_spatial_cells_16x16
from modules.l2.ungrouped_loader import load_ungrouped_candidate_frames

_TOKEN_RE = re.compile(r"\b[a-zA-Z0-9_\-\$]+\b")


def _tokenize_text(text: str) -> List[str]:
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def _create_ocr_engine():
    return RapidOCR(det_limit_side_len=960, det_limit_type="max", use_cls=False)

CACHE_VERSION = "1.0"
THUMB_W = 64
THUMB_H = 36

_FRAME_NUM_RE = re.compile(r"frame_(\d+)", re.IGNORECASE)
_TS_SEC_RE = re.compile(r"(?:^|[_\-])t?(\d+(?:\.\d+)?)s(?:[_\-.]|$)", re.IGNORECASE)
_ANY_NUM_RE = re.compile(r"(\d+)")


def parse_frame_seconds(filename: str, fallback_idx: int = 0) -> float:
    """
    Parse timestamp in seconds strictly from `frame_filename`:
    - `frame_0029.jpg` -> 29.0
    - `frame_01_t15.5s.jpg` -> 15.5
    - fallback to first integer or `fallback_idx`.
    """
    ts_match = _TS_SEC_RE.search(filename)
    if ts_match:
        try:
            return float(ts_match.group(1))
        except ValueError:
            pass
    frame_match = _FRAME_NUM_RE.search(filename)
    if frame_match:
        return float(int(frame_match.group(1)))
    any_match = _ANY_NUM_RE.search(filename)
    if any_match:
        return float(int(any_match.group(1)))
    return float(fallback_idx)


def _load_legacy_ocr_lookup(session_dir: str) -> Dict[str, Dict]:
    """Reuse existing RapidOCR results from `legacy/features_cache.json` if present."""
    leg_path = os.path.join(session_dir, "legacy", "features_cache.json")
    if not os.path.isfile(leg_path):
        return {}
    try:
        with open(leg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        out = {}
        for rec in data.get("frames", []):
            fn = rec.get("filename") or rec.get("frame_filename")
            if fn and "tokens" in rec and "bboxes" in rec:
                out[str(fn)] = rec
        return out
    except Exception:
        return {}


def _compute_single_frame_stats(img_path: str, ocr_engine, legacy_ocr: Optional[Dict] = None) -> Dict:
    """Compute OpenCV visual stats, RapidOCR tokens/boxes (or reuse legacy cache), and compact thumbnails."""
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return {
            "ok": False,
            "laplacian_var": 0.0,
            "tenengrad_energy": 0.0,
            "edge_density": 0.0,
            "foreground_ink_ratio": 0.0,
            "brightness_mean": 0.0,
            "contrast_std": 0.0,
            "tokens": [],
            "num_tokens": 0,
            "unique_tokens": 0,
            "num_boxes": 0,
            "mean_conf": 0.0,
            "min_conf": 0.0,
            "std_conf": 0.0,
            "bboxes": [],
            "spatial_cells": [],
            "text_area_ratio": 0.0,
            "bbox_height_median": 0.0,
            "thumb_gray": np.zeros((THUMB_H, THUMB_W), dtype=np.uint8),
            "thumb_edge": np.zeros((THUMB_H, THUMB_W), dtype=np.uint8),
        }

    img_h, img_w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Sharpness & visual density (OpenCV)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad_energy = float(np.mean(gx * gx + gy * gy))

    edges = cv2.Canny(gray, 80, 160)
    edge_density = float(np.mean(edges > 0))

    # Adaptive foreground ink ratio: pixels differing significantly from median background
    bg_val = float(np.median(gray))
    foreground_ink_ratio = float(np.mean(np.abs(gray.astype(np.float32) - bg_val) > 25.0))
    brightness_mean = float(np.mean(gray) / 255.0)
    contrast_std = float(np.std(gray) / 255.0)

    thumb_gray = cv2.resize(gray, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
    thumb_edge = cv2.resize(edges, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)

    tokens: List[str] = []
    bboxes: List[List[float]] = []
    confs: List[float] = []
    box_areas: List[float] = []
    box_heights: List[float] = []

    if legacy_ocr is not None:
        tokens = [str(t) for t in legacy_ocr.get("tokens", [])]
        confs = [float(c) for c in legacy_ocr.get("confidences", [])]
        for box in legacy_ocr.get("bboxes", []):
            try:
                if len(box) >= 4 and isinstance(box[0], (list, tuple)):
                    xs = [float(p[0]) for p in box]
                    ys = [float(p[1]) for p in box]
                    x1, x2 = min(xs), max(xs)
                    y1, y2 = min(ys), max(ys)
                elif len(box) == 4:
                    x1, y1, x2, y2 = [float(v) for v in box]
                else:
                    continue
                x1, x2 = float(np.clip(x1, 0.0, 1.0)), float(np.clip(x2, 0.0, 1.0))
                y1, y2 = float(np.clip(y1, 0.0, 1.0)), float(np.clip(y2, 0.0, 1.0))
                bboxes.append([x1, y1, x2, y2])
                box_areas.append(max(0.0, x2 - x1) * max(0.0, y2 - y1))
                box_heights.append(max(0.0, y2 - y1))
            except Exception:
                continue
    else:
        # RapidOCR (crop-free full frame, angle cls disabled for lecture frames)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ocr_result, _ = ocr_engine(img_rgb, use_cls=False)

        if ocr_result:
            for item in ocr_result:
                try:
                    pts, text, conf = item[0], str(item[1]), float(item[2])
                except Exception:
                    continue
                xs = [float(p[0]) / max(1, img_w) for p in pts]
                ys = [float(p[1]) / max(1, img_h) for p in pts]
                x1 = float(np.clip(min(xs), 0.0, 1.0))
                y1 = float(np.clip(min(ys), 0.0, 1.0))
                x2 = float(np.clip(max(xs), 0.0, 1.0))
                y2 = float(np.clip(max(ys), 0.0, 1.0))
                bboxes.append([x1, y1, x2, y2])
                confs.append(conf)
                box_areas.append(max(0.0, x2 - x1) * max(0.0, y2 - y1))
                box_heights.append(max(0.0, y2 - y1))
                tokens.extend(_tokenize_text(text))

    spatial_cells = sorted([list(c) for c in get_spatial_cells_16x16(bboxes)])
    unique_tokens = len(set(tokens))

    return {
        "ok": True,
        "laplacian_var": laplacian_var,
        "tenengrad_energy": tenengrad_energy,
        "edge_density": edge_density,
        "foreground_ink_ratio": foreground_ink_ratio,
        "brightness_mean": brightness_mean,
        "contrast_std": contrast_std,
        "tokens": tokens,
        "num_tokens": len(tokens),
        "unique_tokens": unique_tokens,
        "num_boxes": len(bboxes),
        "mean_conf": float(np.mean(confs)) if confs else 0.0,
        "min_conf": float(np.min(confs)) if confs else 0.0,
        "std_conf": float(np.std(confs)) if confs else 0.0,
        "bboxes": bboxes,
        "spatial_cells": spatial_cells,
        "text_area_ratio": float(np.clip(sum(box_areas), 0.0, 1.0)),
        "bbox_height_median": float(np.median(box_heights)) if box_heights else 0.0,
        "thumb_gray": thumb_gray,
        "thumb_edge": thumb_edge,
    }


def build_or_load_session_frame_cache(
    session_dir: str,
    session_id: Optional[str] = None,
    force_recompute: bool = False,
    ocr_engine=None,
) -> Dict:
    """
    Load or build `annotations/frame_cache_meta.json` + `annotations/frame_cache.npz`
    for all chronological L1 candidate frames in `session_dir`.
    """
    sid = session_id or os.path.basename(os.path.normpath(session_dir))
    frames = load_ungrouped_candidate_frames(session_dir, session_id=sid)
    if not frames:
        return {"session_id": sid, "frames": [], "thumbs_gray": np.empty((0, THUMB_H, THUMB_W), dtype=np.uint8), "thumbs_edge": np.empty((0, THUMB_H, THUMB_W), dtype=np.uint8)}

    ann_dir = os.path.join(session_dir, "annotations")
    os.makedirs(ann_dir, exist_ok=True)
    meta_path = os.path.join(ann_dir, "frame_cache_meta.json")
    npz_path = os.path.join(ann_dir, "frame_cache.npz")

    expected_names = [f["frame_filename"] for f in frames]

    if not force_recompute and os.path.isfile(meta_path) and os.path.isfile(npz_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            cached_names = [r["frame_filename"] for r in meta.get("frames", [])]
            if meta.get("version") == CACHE_VERSION and cached_names == expected_names:
                npz = np.load(npz_path)
                return {
                    "session_id": sid,
                    "frames": meta["frames"],
                    "thumbs_gray": npz["thumbs_gray"],
                    "thumbs_edge": npz["thumbs_edge"],
                }
        except Exception:
            pass

    legacy_ocr_map = _load_legacy_ocr_lookup(session_dir)
    if ocr_engine is None and len(legacy_ocr_map) < len(frames):
        ocr_engine = _create_ocr_engine()

    records: List[Dict] = []
    thumbs_gray: List[np.ndarray] = []
    thumbs_edge: List[np.ndarray] = []

    for idx, f_meta in enumerate(frames):
        fname = f_meta["frame_filename"]
        ts_sec = parse_frame_seconds(fname, fallback_idx=idx)
        stats = _compute_single_frame_stats(
            f_meta["img_path"],
            ocr_engine,
            legacy_ocr=legacy_ocr_map.get(fname),
        )
        thumbs_gray.append(stats.pop("thumb_gray"))
        thumbs_edge.append(stats.pop("thumb_edge"))

        records.append({
            "session_id": sid,
            "frame_id": f_meta["frame_id"],
            "frame_filename": fname,
            "chronological_idx": idx,
            "timestamp_sec": ts_sec,
            **stats,
        })

    arr_gray = np.stack(thumbs_gray, axis=0).astype(np.uint8)
    arr_edge = np.stack(thumbs_edge, axis=0).astype(np.uint8)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"version": CACHE_VERSION, "session_id": sid, "frames": records}, f)
    np.savez_compressed(npz_path, thumbs_gray=arr_gray, thumbs_edge=arr_edge)

    return {
        "session_id": sid,
        "frames": records,
        "thumbs_gray": arr_gray,
        "thumbs_edge": arr_edge,
    }

