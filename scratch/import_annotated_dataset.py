import datetime
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import torch
torch.set_num_threads(3)

from modules.l2.feature_extractor import (
    compute_pairwise_transition_features,
    extract_single_frame_features,
    extract_single_frame_vit_embedding,
    get_ocr_engine,
    parse_timestamp_from_filename,
    save_features_to_cache,
)
from modules.l2.grouping_engine import GroupingEngine
from modules.l2.quality_cache import load_or_compute_quality_cache
from modules.l2.reporting import save_grouping_runs_json
from modules.l2_manual_keyframe_curator import save_keyframe_ground_truth

SRC_ROOT = ROOT / "annotated_dataset"
SESSIONS_ROOT = ROOT / "sessions"

VIDEO_MAP: List[Dict[str, str]] = [
    {
        "src_name": "10 Important Python Concepts In 20 Minutes - Indently",
        "session_name": "python_10_concepts_indently",
        "domain": "Coding",
    },
    {
        "src_name": "C++ CLASSES & OBJECTS explained easy \U0001f9cd - Bro Code (1080p, h264)",
        "session_name": "cpp_classes_objects_brocode",
        "domain": "Coding",
    },
    {
        "src_name": "Constructors and Destructors in C++ OOP - Tech By Ralph",
        "session_name": "cpp_constructors_destructors",
        "domain": "Coding",
    },
    {
        "src_name": "Encapsulation and Access Modifiers in C++ OOP",
        "session_name": "cpp_encapsulation_access_modifiers",
        "domain": "Coding",
    },
    {
        "src_name": "Related Rates - Water Flows into a Cylindrical Tank - The Organic Chemistry Tutor",
        "session_name": "math_related_rates_cylindrical_tank",
        "domain": "Math",
    },
]

PARTITION_NAME_A2 = "A2: Improved Asymmetric (Default)"


def _copy_images(src_dir: Path, dst_dir: Path) -> List[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        [p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")],
        key=lambda p: (parse_timestamp_from_filename(p.name)[0], p.name),
    )
    copied = []
    for p in files:
        target = dst_dir / p.name
        if not target.exists():
            shutil.copy2(p, target)
        copied.append(target)
    return copied


def process_one_session(spec: Dict[str, str], ocr_engine) -> Dict:
    src_dir = SRC_ROOT / spec["src_name"]
    if not src_dir.exists():
        # Match by prefix in case OS console encoding differs on emoji
        prefix = spec["src_name"][:25]
        matches = [d for d in SRC_ROOT.iterdir() if d.is_dir() and d.name.startswith(prefix)]
        if len(matches) != 1:
            raise FileNotFoundError(f"Could not uniquely locate source folder for '{spec['src_name']}'")
        src_dir = matches[0]

    sess_name = spec["session_name"]
    sess_dir = SESSIONS_ROOT / sess_name
    sess_dir.mkdir(parents=True, exist_ok=True)

    done_marker = sess_dir / "level2" / "l2_2_ground_truth.csv"
    runs_marker = sess_dir / "level2" / "grouping_runs.json"
    if done_marker.exists() and runs_marker.exists():
        print(f"[{sess_name}] Already imported & processed, skipping.", flush=True)
        return {"session_name": sess_name, "domain": spec["domain"], "skipped": True}

    orig_src = next((d for d in src_dir.iterdir() if d.is_dir() and "org" in d.name.lower()), None)
    cand_src = src_dir / "candidate_frames"
    final_src = src_dir / "keyframes" / "final"
    state_src = src_dir / "keyframes" / "state"

    assert cand_src.exists(), f"Missing candidate_frames in {src_dir}"
    assert final_src.exists() and state_src.exists(), f"Missing keyframes/final or state in {src_dir}"

    orig_copied = []
    crops_copied = []
    if orig_src is not None:
        orig_copied = _copy_images(orig_src, sess_dir / "original_frames")
        # Mirror original sequential frames to v3_crops so L1 Inference "Select Existing Batch Crop Session" detects it cleanly
        crops_copied = _copy_images(orig_src, sess_dir / "v3_crops")

    cand_copied = _copy_images(cand_src, sess_dir / "v3_candidate_frames")
    if not crops_copied:
        crops_copied = _copy_images(cand_src, sess_dir / "v3_crops")

    final_names = {p.name for p in final_src.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    state_names = {p.name for p in state_src.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    assert not (final_names & state_names), f"Overlap between final and state in {sess_name}: {final_names & state_names}"
    cand_names = {p.name for p in cand_copied}
    assert (final_names | state_names).issubset(cand_names), f"GT keyframes missing from candidates in {sess_name}"

    print(f"\n[{sess_name}] Files staged: orig={len(orig_copied)}, v3_crops={len(crops_copied)}, cands={len(cand_copied)} | final={len(final_names)}, state={len(state_names)}", flush=True)

    # 1. Extract L2 features (OCR + Layout + ViT) & pairwise transitions
    t0 = time.time()
    frame_records = []
    vit_embeddings = {}
    for idx, p in enumerate(cand_copied):
        f_rec = extract_single_frame_features(str(p), candidate_idx=idx, ocr_engine=ocr_engine)
        frame_records.append(f_rec)
        emb = extract_single_frame_vit_embedding(str(p))
        if emb is not None:
            vit_embeddings[f_rec["filename"]] = emb
        if (idx + 1) % 10 == 0 or (idx + 1) == len(cand_copied):
            print(f"  [{sess_name}] frame {idx+1}/{len(cand_copied)} ({time.time()-t0:.1f}s)", flush=True)
        time.sleep(0.01)

    transition_records = []
    for i in range(len(cand_copied) - 1):
        t_rec = compute_pairwise_transition_features(
            frame_records[i],
            frame_records[i + 1],
            str(cand_copied[i]),
            str(cand_copied[i + 1]),
            vit_embeddings.get(frame_records[i]["filename"]),
            vit_embeddings.get(frame_records[i + 1]["filename"]),
        )
        transition_records.append(t_rec)

    save_features_to_cache(str(sess_dir), frame_records, transition_records, vit_embeddings)
    all_fns = [f["filename"] for f in frame_records]
    load_or_compute_quality_cache(str(sess_dir), all_fns, q_min=0.20)

    # 2. Run 3-way L2.1 Grouping (exact default UI parameters from modules/l2_grouping_lab.py)
    config_a1 = {"ssim": 0.40, "ocr": 0.40, "layout": 0.20, "threshold": 0.35}
    scores_a1, preds_a1 = GroupingEngine.run_approach_a1(transition_records, config_a1, 0.35)
    groups_a1 = GroupingEngine.partition_groups(frame_records, preds_a1)

    config_a2 = {
        "ssim": 0.40, "ocr": 0.40, "layout": 0.20, "threshold": 0.35,
        "min_tokens": 3, "use_layout": True, "ssim_gate": 0.025,
        "use_boilerplate": True, "use_transient_bridge": True,
    }
    scores_a2, preds_a2, _ = GroupingEngine.run_approach_a2(
        transition_records, config_a2, 0.35, min_tokens=3, use_layout=True,
        ssim_gate_thresh=0.025, frames=frame_records, use_boilerplate=True, use_transient_bridge=True,
    )
    groups_a2 = GroupingEngine.partition_groups(frame_records, preds_a2)

    has_vit = len(vit_embeddings) > 0
    config_b2 = {
        "ssim": 1.0, "ocr": 1.0, "layout": 1.0, "vit": 0.5, "threshold": 0.35,
        "min_tokens": 3, "use_layout": True, "ssim_gate": 0.025,
        "use_boilerplate": True, "use_transient_bridge": True,
    }
    scores_b2, preds_b2, _ = GroupingEngine.run_approach_b2(
        transition_records, config_b2, 0.35, min_tokens=3, use_layout=True,
        vit_available=has_vit, ssim_gate_thresh=0.025, frames=frame_records,
        use_boilerplate=True, use_transient_bridge=True,
    )
    groups_b2 = GroupingEngine.partition_groups(frame_records, preds_b2)

    divergences = GroupingEngine.find_divergences_3way(
        transition_records, scores_a1, preds_a1, 0.35, scores_a2, preds_a2, 0.35, scores_b2, preds_b2, 0.35
    )

    run_payload = {
        "session_name": sess_name,
        "updated_at": datetime.datetime.now().isoformat(),
        "approach_a1": {"config": config_a1, "num_groups": len(groups_a1), "groups": groups_a1, "scores": scores_a1, "preds": preds_a1},
        "approach_a2": {"config": config_a2, "num_groups": len(groups_a2), "groups": groups_a2, "scores": scores_a2, "preds": preds_a2},
        "approach_b2": {"config": config_b2, "num_groups": len(groups_b2), "groups": groups_b2, "scores": scores_b2, "preds": preds_b2},
        "divergences_count": len(divergences),
    }
    save_grouping_runs_json(str(sess_dir), run_payload)

    # 3. Map ground-truth final & state frames into A2 group IDs and save l2_2_ground_truth.csv
    fn_to_gid = {}
    for g in groups_a2:
        gid = int(g["group_id"])
        for gf in g.get("frames", []):
            fn_to_gid[gf["filename"]] = gid

    now_iso = datetime.datetime.now().isoformat()
    gt_dict = {}
    for f_rec in frame_records:
        fn = f_rec["filename"]
        if fn in final_names:
            role = "final"
        elif fn in state_names:
            role = "state"
        else:
            continue
        gt_dict[fn] = {
            "role_type": role,
            "group_id": fn_to_gid[fn],
            "timestamp_str": f_rec["timestamp_str"],
            "timestamp_sec": float(f_rec["timestamp_sec"]),
            "is_keyframe": 1,
            "annotated_at": now_iso,
        }

    gt_csv_path = save_keyframe_ground_truth(str(sess_dir), sess_name, PARTITION_NAME_A2, gt_dict)
    dt = time.time() - t0
    print(
        f"[{sess_name}] DONE in {dt:.1f}s | A1={len(groups_a1)} A2={len(groups_a2)} B2={len(groups_b2)} groups | "
        f"GT saved ({len(gt_dict)} rows: {len(final_names)} final + {len(state_names)} state) -> {Path(gt_csv_path).name}",
        flush=True,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(1.5)
    return {
        "session_name": sess_name,
        "domain": spec["domain"],
        "orig": len(orig_copied),
        "cands": len(cand_copied),
        "a1_groups": len(groups_a1),
        "a2_groups": len(groups_a2),
        "b2_groups": len(groups_b2),
        "final": len(final_names),
        "state": len(state_names),
        "bg": len(cand_copied) - len(gt_dict),
        "sec": round(dt, 1),
    }


def main():
    ocr_engine = get_ocr_engine()
    summary = []
    for spec in VIDEO_MAP:
        summary.append(process_one_session(spec, ocr_engine))
    print("\n=== IMPORT SUMMARY ===")
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()

