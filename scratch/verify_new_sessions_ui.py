import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

torch.set_num_threads(2)

from modules.l2.feature_extractor import load_cached_features
from modules.l2.quality_cache import resolve_candidate_image_dir
from modules.l2_manual_keyframe_curator import load_keyframe_ground_truth
from modules.l2_supervised_pilot_lab import (
    MODEL_REGIMES,
    _cached_session_bundle,
    _parse_regime_to_ckpt,
    _run_checkpoint_inference,
)

EXPECTED = {
    "python_10_concepts_indently": {"orig": 1130, "cands": 102, "final": 13, "state": 79},
    "cpp_classes_objects_brocode": {"orig": 655, "cands": 68, "final": 17, "state": 43},
    "cpp_constructors_destructors": {"orig": 695, "cands": 70, "final": 19, "state": 38},
    "cpp_encapsulation_access_modifiers": {"orig": 557, "cands": 52, "final": 15, "state": 31},
    "math_related_rates_cylindrical_tank": {"orig": 311, "cands": 28, "final": 8, "state": 15},
}

PARTITION = "A2: Improved Asymmetric (Default)"


def main():
    print("=== 1. VERIFYING DISK LAYOUT, CACHES, GROUPING & GROUND TRUTH ===")
    for sname, exp in EXPECTED.items():
        sdir = ROOT / "sessions" / sname
        n_orig = sum(1 for _ in (sdir / "original_frames").iterdir())
        n_v3c = sum(1 for _ in (sdir / "v3_crops").iterdir())
        n_cand = sum(1 for _ in (sdir / "v3_candidate_frames").iterdir())
        assert n_orig == exp["orig"], f"{sname} orig {n_orig} != {exp['orig']}"
        assert n_v3c == exp["orig"], f"{sname} v3_crops {n_v3c} != {exp['orig']}"
        assert n_cand == exp["cands"], f"{sname} cands {n_cand} != {exp['cands']}"

        assert resolve_candidate_image_dir(str(sdir)).endswith("v3_candidate_frames")
        fc, vit = load_cached_features(str(sdir))
        assert fc is not None and fc["num_frames"] == exp["cands"]
        assert vit is not None and len(vit) == exp["cands"]

        runs = json.loads((sdir / "level2" / "grouping_runs.json").read_text("utf-8"))
        for k in ("approach_a1", "approach_a2", "approach_b2"):
            assert len(runs[k]["groups"]) >= 1

        gt_dict = load_keyframe_ground_truth(str(sdir), partition_name=PARTITION)
        n_f = sum(1 for r in gt_dict.values() if r["role_type"] == "final")
        n_s = sum(1 for r in gt_dict.values() if r["role_type"] == "state")
        assert n_f == exp["final"] and n_s == exp["state"], (
            f"{sname} GT mismatch: F={n_f}/{exp['final']}, S={n_s}/{exp['state']}"
        )

        # Verify L2.2 Supervised Pilot feature builder + GRU live inference works cleanly
        bundle = _cached_session_bundle(sname, PARTITION)
        assert bundle is not None
        df_feat, vit_mat, e1_set, _ = bundle
        assert len(df_feat) == exp["cands"]
        print(
            f"  [OK] {sname:38s} | orig/v3_crops={n_orig:4d} | cands={n_cand:3d} | "
            f"A1={runs['approach_a1']['num_groups']:2d} A2={runs['approach_a2']['num_groups']:2d} B2={runs['approach_b2']['num_groups']:2d} | "
            f"GT={n_f}F+{n_s}S ({len(gt_dict)}) | E1_K={len(e1_set)}"
        )

    import joblib
    preprocs = joblib.load("scratch/l2_supervised_pilot/preprocessors.joblib")
    _, fcfg, ckpt_path, _ = _parse_regime_to_ckpt("GRU", MODEL_REGIMES["GRU"][0], "3cls")
    b_math = _cached_session_bundle("math_related_rates_cylindrical_tank", PARTITION)
    pred_math = _run_checkpoint_inference(b_math[0], b_math[1], preprocs, "GRU", fcfg, ckpt_path, "3cls")
    assert len(pred_math) == 28
    print(f"  [INFER OK] BiGRU OfflineCompact on math_related_rates_cylindrical_tank: mean prob_kf={pred_math['prob_kf'].mean():.3f}")

    print("\n=== 2. HEADLESS STREAMLIT APPTEST ACROSS L1, L2.1, MANUAL CURATOR, L2.2 & PILOT ===")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"App startup exception: {at.exception}"

    def _switch_mod(name):
        sb = next(w for w in at.sidebar.selectbox if w.label == "Select Lab Module")
        if sb.value != name:
            sb.set_value(name).run()
        assert not at.exception, f"Module '{name}' exception: {at.exception}"

    # Check L1 Inference dropdown contains all 5 new sessions
    _switch_mod("L1 Inference")
    l1_sb = next(w for w in at.selectbox if w.label == "Select Session")
    for sname in EXPECTED:
        assert sname in l1_sb.options, f"L1 Inference missing {sname} in {l1_sb.options}"
    print("  [APPTEST OK] L1 Inference detects all 5 new sessions in Select Session dropdown")

    # Check Level 2 Grouping Lab
    _switch_mod("Level 2 Grouping Lab")
    l2_sb = next(w for w in at.selectbox if w.label == "Select Session")
    for sname in EXPECTED:
        assert sname in l2_sb.options, f"L2 Grouping missing {sname}"
    l2_sb.set_value("cpp_classes_objects_brocode").run()
    assert not at.exception, f"L2 Grouping failed: {at.exception}"
    print("  [APPTEST OK] Level 2 Grouping Lab rendered cpp_classes_objects_brocode cleanly")

    # Check Manual Keyframe Selector & GT loading
    _switch_mod("Manual Keyframe Selector")
    mc_sb = next(w for w in at.selectbox if w.label == "Select Session")
    for sname in EXPECTED:
        assert sname in mc_sb.options, f"Manual Curator missing {sname}"
    mc_sb.set_value("math_related_rates_cylindrical_tank").run()
    assert not at.exception, f"Manual Curator failed: {at.exception}"
    print("  [APPTEST OK] Manual Keyframe Selector loaded math_related_rates_cylindrical_tank GT cleanly")

    # Check Level 2.2 Keyframe Lab
    _switch_mod("Level 2.2 Keyframe Lab")
    k2_sb = next(w for w in at.selectbox if w.label == "Select Session")
    for sname in EXPECTED:
        assert sname in k2_sb.options, f"L2.2 Lab missing {sname}"
    k2_sb.set_value("cpp_constructors_destructors").run()
    assert not at.exception, f"L2.2 Lab failed: {at.exception}"
    print("  [APPTEST OK] Level 2.2 Keyframe Lab rendered cpp_constructors_destructors cleanly")

    # Check L2.2 Supervised Pilot
    _switch_mod("L2.2 Supervised Pilot")
    sp_sb = next(w for w in at.selectbox if w.label == "Select Video Session")
    for sname in EXPECTED:
        assert sname in sp_sb.options, f"Supervised Pilot missing {sname}"
    sp_sb.set_value("cpp_encapsulation_access_modifiers").run()
    assert not at.exception, f"Supervised Pilot failed: {at.exception}"
    print("  [APPTEST OK] L2.2 Supervised Pilot loaded cpp_encapsulation_access_modifiers with GT cleanly")

    print("\nALL 5 IMPORTED SESSIONS PASSED END-TO-END ACROSS ALL UI TABS.")


if __name__ == "__main__":
    main()
