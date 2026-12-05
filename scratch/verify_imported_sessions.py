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

import numpy as np
import pandas as pd

from modules.l2.feature_extractor import load_cached_features
from modules.l2_manual_keyframe_curator import load_keyframe_ground_truth
from modules.l2_supervised_pilot_lab import _cached_session_bundle

EXPECTED = {
    "python_10_concepts_indently": {"orig": 1130, "cands": 102, "final": 13, "state": 79},
    "cpp_classes_objects_brocode": {"orig": 655, "cands": 68, "final": 17, "state": 43},
    "cpp_constructors_destructors": {"orig": 695, "cands": 70, "final": 19, "state": 38},
    "cpp_encapsulation_access_modifiers": {"orig": 557, "cands": 52, "final": 15, "state": 31},
    "math_related_rates_cylindrical_tank": {"orig": 311, "cands": 28, "final": 8, "state": 15},
}


def main():
    for s, exp in EXPECTED.items():
        sd = ROOT / "sessions" / s
        n_orig = sum(1 for _ in (sd / "original_frames").iterdir())
        n_v3c = sum(1 for _ in (sd / "v3_crops").iterdir())
        n_cand = sum(1 for _ in (sd / "v3_candidate_frames").iterdir())
        assert n_orig == exp["orig"], f"{s} orig={n_orig} != {exp['orig']}"
        assert n_v3c == exp["orig"], f"{s} v3_crops={n_v3c} != {exp['orig']}"
        assert n_cand == exp["cands"], f"{s} cands={n_cand} != {exp['cands']}"

        fc, vit = load_cached_features(str(sd))
        assert fc is not None and len(fc["frames"]) == exp["cands"]
        assert vit is not None and len(vit) == exp["cands"]
        runs = json.loads((sd / "level2" / "grouping_runs.json").read_text("utf-8"))
        assert "approach_a1" in runs and "approach_a2" in runs and "approach_b2" in runs

        gt = load_keyframe_ground_truth(str(sd), "A2: Improved Asymmetric (Default)")
        n_fin = sum(1 for r in gt.values() if r["role_type"] == "final")
        n_st = sum(1 for r in gt.values() if r["role_type"] == "state")
        assert n_fin == exp["final"] and n_st == exp["state"], f"{s} GT mismatch {n_fin}F/{n_st}S"

        bundle = _cached_session_bundle(s, "A2: Improved Asymmetric (Default)")
        assert bundle is not None and len(bundle[0]) == exp["cands"]
        print(
            f"[DISK+LOADER OK] {s:36s} | orig={n_orig:4d} cands={n_cand:3d} "
            f"A1={runs['approach_a1']['num_groups']:2d} A2={runs['approach_a2']['num_groups']:2d} B2={runs['approach_b2']['num_groups']:2d} | GT={n_fin}F+{n_st}S"
        )

    # Headless Streamlit AppTest across all downstream & L1 tabs (clean instance per module)
    from streamlit.testing.v1 import AppTest

    def _run_module(mod_name: str):
        inst = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        inst.session_state["selected_module"] = mod_name
        inst.run()
        assert not inst.exception, f"{mod_name} load exception: {inst.exception}"
        return inst

    # 1. L1 Inference dropdown detection
    at = _run_module("L1 Inference")
    l1_sb = next(sb for sb in at.selectbox if sb.label == "Select Session")
    for s in EXPECTED:
        assert s in l1_sb.options, f"Missing {s} in L1 Inference"
    l1_sb.set_value("cpp_classes_objects_brocode").run()
    assert not at.exception
    print("[APPTEST OK] L1 Inference detects & loads cpp_classes_objects_brocode")

    # 2. Level 2 Grouping Lab detection
    at = _run_module("Level 2 Grouping Lab")
    l2_sb = next(sb for sb in at.selectbox if sb.label == "Select Session")
    for s in EXPECTED:
        assert s in l2_sb.options, f"Missing {s} in L2 Grouping Lab"
    l2_sb.set_value("python_10_concepts_indently").run()
    assert not at.exception
    print("[APPTEST OK] Level 2 Grouping Lab detects & loads python_10_concepts_indently")

    # 3. Manual Keyframe Selector detection & GT load
    at = _run_module("Manual Keyframe Selector")
    mk_sb = next(sb for sb in at.selectbox if sb.label == "Select Session")
    for s in EXPECTED:
        assert s in mk_sb.options, f"Missing {s} in Manual Keyframe Selector"
    mk_sb.set_value("math_related_rates_cylindrical_tank").run()
    assert not at.exception
    print("[APPTEST OK] Manual Keyframe Selector detects & loads math_related_rates_cylindrical_tank GT")

    # 4. Level 2.2 Keyframe Lab detection
    at = _run_module("Level 2.2 Keyframe Lab")
    k2_sb = next(sb for sb in at.selectbox if sb.label == "Select Session")
    for s in EXPECTED:
        assert s in k2_sb.options, f"Missing {s} in Level 2.2 Keyframe Lab"
    k2_sb.set_value("cpp_constructors_destructors").run()
    assert not at.exception
    print("[APPTEST OK] Level 2.2 Keyframe Lab detects & loads cpp_constructors_destructors")

    # 5. L2.2 Supervised Pilot detection & live evaluation against imported GT
    at = _run_module("L2.2 Supervised Pilot")
    sup_sb = next(sb for sb in at.selectbox if sb.label == "Select Video Session")
    for s in EXPECTED:
        assert s in sup_sb.options, f"Missing {s} in L2.2 Supervised Pilot"
    sup_sb.set_value("python_10_concepts_indently").run()
    assert not at.exception
    print("[APPTEST OK] L2.2 Supervised Pilot detects & evaluates python_10_concepts_indently with 0 exceptions")

    print("ALL 5 IMPORTED SESSIONS VERIFIED ACROSS L1 & L2 UI.")


if __name__ == "__main__":
    main()
