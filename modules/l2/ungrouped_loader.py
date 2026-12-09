"""
Ungrouped chronological Level 1 candidate-frame loader.

Provides direct access to L1 candidate frames per session without requiring
Level 2.1 grouping (`grouping_runs.json`) or invoking `GroupingEngine`.
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

from modules.l2.quality_cache import resolve_candidate_image_dir

VALID_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

_TS_SEC_RE = re.compile(r"(?:^|[_\-])t?(\d+(?:\.\d+)?)s(?:[_\-.]|$)", re.IGNORECASE)
_NUM_RE = re.compile(r"(\d+)")


def _parse_timestamp_from_filename(filename: str) -> Optional[float]:
    """Extract a timestamp in seconds from a frame filename if present."""
    match = _TS_SEC_RE.search(filename)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _natural_sort_key(filename: str) -> Tuple:
    """Natural sort key splitting digits and text for deterministic ordering."""
    parts = _NUM_RE.split(filename.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _format_timestamp_str(ts_sec: Optional[float]) -> str:
    """Format seconds as MM:SS.ss or empty string if unavailable."""
    if ts_sec is None:
        return ""
    mins = int(ts_sec // 60)
    secs = ts_sec % 60.0
    return f"{mins:02d}:{secs:05.2f}"


def _load_cached_timestamps(session_dir: str) -> Dict[str, Tuple[Optional[float], str]]:
    """
    Optionally read timestamps from `level2/features_cache.json` if it exists.
    Never reads `grouping_runs.json`.
    """
    cache_path = os.path.join(session_dir, "level2", "features_cache.json")
    if not os.path.isfile(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        frames = data.get("frames", [])
        if not isinstance(frames, list):
            return {}
        out: Dict[str, Tuple[Optional[float], str]] = {}
        for rec in frames:
            if not isinstance(rec, dict):
                continue
            fname = rec.get("filename") or rec.get("frame_filename")
            if not fname:
                continue
            ts_sec = rec.get("timestamp_sec")
            try:
                ts_val = float(ts_sec) if ts_sec is not None else None
            except (TypeError, ValueError):
                ts_val = None
            ts_str = str(rec.get("timestamp_str") or "")
            out[str(fname)] = (ts_val, ts_str)
        return out
    except Exception:
        return {}


def list_l1_candidate_sessions(sessions_root: str) -> List[str]:
    """
    Return sorted session folder names under `sessions_root` that contain
    a valid L1 candidate-frame directory, independent of `grouping_runs.json`.
    """
    if not os.path.isdir(sessions_root):
        return []
    valid_sessions: List[str] = []
    for entry in sorted(os.listdir(sessions_root)):
        session_dir = os.path.join(sessions_root, entry)
        if not os.path.isdir(session_dir):
            continue
        try:
            cand_dir = resolve_candidate_image_dir(session_dir)
        except FileNotFoundError:
            continue
        if cand_dir and os.path.isdir(cand_dir):
            has_img = any(
                f.lower().endswith(VALID_IMAGE_EXTS)
                for f in os.listdir(cand_dir)
                if os.path.isfile(os.path.join(cand_dir, f))
            )
            if has_img:
                valid_sessions.append(entry)
    return valid_sessions


def load_ungrouped_candidate_frames(session_dir: str, session_id: Optional[str] = None) -> List[Dict]:
    """
    Load all L1 candidate frames for a single session in chronological order
    without requiring `grouping_runs.json` or `GroupingEngine`.

    Returns a list of dicts with:
      session_id, frame_id, frame_filename, img_path, timestamp_sec,
      timestamp_str, chronological_idx, group_id (None).
    """
    if not os.path.isdir(session_dir):
        return []

    try:
        cand_dir = resolve_candidate_image_dir(session_dir)
    except FileNotFoundError:
        return []
    if not cand_dir or not os.path.isdir(cand_dir):
        return []

    sid = session_id or os.path.basename(os.path.normpath(session_dir))
    cached_ts = _load_cached_timestamps(session_dir)

    raw_items: List[Dict] = []
    for fname in os.listdir(cand_dir):
        if not fname.lower().endswith(VALID_IMAGE_EXTS):
            continue
        img_path = os.path.join(cand_dir, fname)
        if not os.path.isfile(img_path):
            continue

        ts_val, ts_str = cached_ts.get(fname, (None, ""))
        if ts_val is None:
            ts_val = _parse_timestamp_from_filename(fname)
        if not ts_str and ts_val is not None:
            ts_str = _format_timestamp_str(ts_val)

        raw_items.append({
            "session_id": sid,
            "frame_id": os.path.splitext(fname)[0],
            "frame_filename": fname,
            "img_path": img_path,
            "timestamp_sec": ts_val,
            "timestamp_str": ts_str,
            "group_id": None,
        })

    # Sort chronologically: use timestamp_sec only when every frame has one;
    # otherwise natural filename order preserves true chronological sequence
    # even when features_cache.json is missing newly added frames.
    all_have_ts = all(x["timestamp_sec"] is not None for x in raw_items)
    raw_items.sort(
        key=lambda x: (
            x["timestamp_sec"] if all_have_ts else 0.0,
            _natural_sort_key(x["frame_filename"]),
        )
    )

    for idx, item in enumerate(raw_items):
        item["chronological_idx"] = idx

    return raw_items

