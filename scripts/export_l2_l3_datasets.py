"""
Phase 2 Dataset Exporter (parallelized across sessions, zero Streamlit imports in workers):
Builds/loads `annotations/frame_cache.*` for all reviewed sessions and exports:
  datasets/L2/{combined, slides, math, coding}.csv
  datasets/L3/{combined, slides, math, coding}.csv
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path
import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.features.frame_cache import build_or_load_session_frame_cache, _create_ocr_engine
from modules.features.l2_extractor import L2FeatureExtractor
from modules.features.l3_extractor import L3FeatureExtractor

_WORKER_OCR = None


def _init_worker():
    global _WORKER_OCR
    cv2.setNumThreads(1)
    _WORKER_OCR = _create_ocr_engine()


def _load_meta_and_gt(sdir: Path):
    meta_path = sdir / "annotations" / "ungrouped_curation_meta.json"
    gt_path = sdir / "annotations" / "l2_2_ungrouped_ground_truth.csv"
    if not meta_path.is_file() or not gt_path.is_file():
        return None, None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("is_fully_reviewed", False):
        return meta, None
    df_gt = pd.read_csv(gt_path)
    gt_map = {}
    for _, row in df_gt.iterrows():
        fn = str(row.get("frame_filename", "")).strip()
        if fn:
            gt_map[fn] = {"role_type": str(row.get("role_type", "state")).strip()}
    return meta, gt_map


def _process_one_session(args):
    session_dir_str, domain_type, gt_map = args
    sdir = Path(session_dir_str)
    sname = sdir.name
    t0 = time.time()
    cache_bundle = build_or_load_session_frame_cache(session_dir_str, session_id=sname, ocr_engine=_WORKER_OCR)

    df_l2 = L2FeatureExtractor.extract_session(cache_bundle, domain_type=domain_type, gt_map=gt_map)
    state_fns = [fn for fn, ann in gt_map.items() if ann.get("role_type") in ("state", "final")]
    df_l3 = L3FeatureExtractor.extract_session(
        cache_bundle,
        state_filenames=state_fns,
        domain_type=domain_type,
        gt_map=gt_map,
    )
    return sname, df_l2, df_l3, domain_type, time.time() - t0


def main():
    sessions_root = ROOT / "sessions"
    out_l2_dir = ROOT / "datasets" / "L2"
    out_l3_dir = ROOT / "datasets" / "L3"
    out_l2_dir.mkdir(parents=True, exist_ok=True)
    out_l3_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    skipped = []
    for sdir in sorted(sessions_root.iterdir()):
        if not sdir.is_dir():
            continue
        sname = sdir.name
        meta, gt_map = _load_meta_and_gt(sdir)
        if meta is None:
            skipped.append((sname, "no_meta_or_gt"))
            continue
        if not meta.get("is_fully_reviewed", False):
            skipped.append((sname, "not_fully_reviewed"))
            continue
        if not (sdir / "candidate_frames").is_dir():
            skipped.append((sname, "no_candidate_frames"))
            continue
        if not gt_map:
            skipped.append((sname, "empty_ground_truth"))
            continue
        tasks.append((str(sdir), meta.get("domain_type", "Slides"), gt_map))

    # Process smallest sessions first so cached & small sessions complete immediately
    tasks.sort(key=lambda t: len(list((Path(t[0]) / "candidate_frames").iterdir())))
    print(f"Queued {len(tasks)} reviewed sessions (skipped {len(skipped)}).", flush=True)

    l2_dfs = []
    l3_dfs = []
    t_start = time.time()

    with ProcessPoolExecutor(max_workers=3, initializer=_init_worker) as pool:
        futures = {pool.submit(_process_one_session, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            sname, df_l2, df_l3, status, dt = fut.result()
            print(f"[Done] {sname:35s} ({status:6s}) | L2={len(df_l2):4d}, L3={len(df_l3):3d} | {dt:.1f}s", flush=True)
            if not df_l2.empty:
                l2_dfs.append(df_l2)
            if df_l3 is not None and not df_l3.empty:
                l3_dfs.append(df_l3)

    print(f"\nTotal extraction time: {time.time() - t_start:.1f}s", flush=True)
    if skipped:
        print("Skipped sessions:", skipped)

    l2_all = pd.concat(l2_dfs, ignore_index=True)
    l3_all = pd.concat(l3_dfs, ignore_index=True)

    for level_name, df_all, target_col, out_dir in [
        ("L2", l2_all, "state_frame", out_l2_dir),
        ("L3", l3_all, "final_frame", out_l3_dir),
    ]:
        df_all.to_csv(out_dir / "combined.csv", index=False)
        print(f"\n=== {level_name} Dataset Summary ===")
        for dom in ["Slides", "Math", "Coding"]:
            sub = df_all[df_all["domain_type"] == dom]
            sub.to_csv(out_dir / f"{dom.lower()}.csv", index=False)
            pos = int(sub[target_col].sum())
            n_sess = sub["session_id"].nunique()
            print(f"  {dom:7s}: sessions={n_sess:2d}, rows={len(sub):4d}, pos={pos:4d} ({100*pos/max(1,len(sub)):5.1f}%)")
        pos_all = int(df_all[target_col].sum())
        print(f"  {'Combined':7s}: sessions={df_all['session_id'].nunique():2d}, rows={len(df_all):4d}, pos={pos_all:4d} ({100*pos_all/max(1,len(df_all)):5.1f}%)")


if __name__ == "__main__":
    main()
