import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
sys.path.insert(0, str(ROOT))

import joblib
from modules.l2.feature_extractor import load_cached_features
from modules.l2.quality_cache import load_or_compute_quality_cache
from modules.l2_supervised_pilot_lab import (
    MODEL_REGIMES,
    PREPROC_PATH,
    _apply_decision_rule,
    _compute_gt_metrics,
    _extract_session_features,
    _parse_regime_to_ckpt,
    _run_checkpoint_inference,
)


def main():
    preprocs = joblib.load(PREPROC_PATH)

    # 1. Test live inference on UNSEEN streamlit-session across ALL 28 checkpoints (14 configs x 2 tasks)
    unseen_dir = str(ROOT / "sessions" / "streamlit-session")
    fc, vit = load_cached_features(unseen_dir)
    gr = json.loads((Path(unseen_dir) / "level2" / "grouping_runs.json").read_text(encoding="utf-8"))
    groups = gr["approach_a2"]["groups"]
    all_fns = [f["filename"] for f in fc["frames"]]
    qc = load_or_compute_quality_cache(unseen_dir, all_fns, q_min=0.20)
    df_unseen, vit_unseen = _extract_session_features("streamlit-session", groups, fc, vit, qc.get("frames", {}))
    assert len(df_unseen) == 725, f"Expected 725 unseen frames, got {len(df_unseen)}"
    print(f"[UNSEEN SESSION] Extracted {df_unseen.shape} from streamlit-session ({len(groups)} groups)")

    tested_ckpts = 0
    for arch, regimes in MODEL_REGIMES.items():
        for reg in regimes:
            for tkey in ["bin", "3cls"]:
                tag, fcfg, cpath, _ = _parse_regime_to_ckpt(arch, reg, tkey)
                cpath_abs = ROOT / cpath
                assert cpath_abs.exists(), f"Missing checkpoint {cpath_abs}"
                pdf = _run_checkpoint_inference(df_unseen, vit_unseen, preprocs, arch, fcfg, cpath_abs, tkey)
                assert not pdf["prob_kf"].isna().any()
                sm, pr = _apply_decision_rule(pdf, tkey, "Top-K" if tkey == "bin" else "Argmax", 0.50, 73)
                tested_ckpts += 1
                if tkey == "3cls" or "Best Overall" in reg or "Strictly Causal" in reg:
                    print(f"  {tag}_{tkey}: mean_p={pdf['prob_kf'].mean():.3f}, pred_k={int(sm.sum())}, final={int((pr=='final').sum())}, state={int((pr=='state').sum())}")

    print(f"[ALL CHECKPOINTS OK] Tested {tested_ckpts}/28 checkpoints cleanly on unseen streamlit-session!")

    # 2. Test annotated MATH-SESSION Live vs Held-Out LOSO parity
    math_dir = str(ROOT / "sessions" / "MATH-SESSION")
    fc_m, vit_m = load_cached_features(math_dir)
    gr_m = json.loads((Path(math_dir) / "level2" / "grouping_runs.json").read_text(encoding="utf-8"))
    groups_m = gr_m["approach_a2"]["groups"]
    qc_m = load_or_compute_quality_cache(math_dir, [f["filename"] for f in fc_m["frames"]], q_min=0.20)
    df_m, vit_mat_m = _extract_session_features("MATH-SESSION", groups_m, fc_m, vit_m, qc_m.get("frames", {}))
    gt_m = pd.read_csv(Path(math_dir) / "level2" / "l2_2_ground_truth.csv")
    gt_map_m = dict(zip(gt_m["frame_filename"], gt_m["role_type"]))
    _, fcfg_b, cpath_b, _ = _parse_regime_to_ckpt("GRU", MODEL_REGIMES["GRU"][0], "bin")
    pdf_m = _run_checkpoint_inference(df_m, vit_mat_m, preprocs, "GRU", fcfg_b, ROOT / cpath_b, "bin")
    pdf_m["gt_role"] = [gt_map_m.get(fn, "none") for fn in pdf_m["filename"]]
    sm_m, _ = _apply_decision_rule(pdf_m, "bin", "Threshold", 0.50, 35)
    pdf_m["is_selected"] = sm_m
    gm_m = _compute_gt_metrics(pdf_m, "is_selected")
    print(f"[MATH-SESSION LIVE] BiGRU_OfflineCompact_bin: K={gm_m['Pred_K']}, TP={gm_m['TP']}, FP={gm_m['FP']}, FN={gm_m['FN']}, F1={gm_m['F1']:.4f}")
    assert gm_m["F1"] == 1.0, f"Expected F1=1.0 on MATH-SESSION live BiGRU_OfflineCompact_bin, got {gm_m}"

    # 3. Smoke-test Streamlit AppTest if supported
    try:
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        at.run()
        # Click new tab button
        tab_btn = [b for b in at.button if b.label == "L2.2 Supervised Pilot"]
        assert len(tab_btn) == 1, f"Missing L2.2 Supervised Pilot tab button! Found: {[b.label for b in at.button]}"
        tab_btn[0].click().run()
        assert not at.exception, f"AppTest raised exception: {at.exception}"
        print(f"[STREAMLIT APPTEST OK] Tab 'L2.2 Supervised Pilot' rendered cleanly! Selectboxes={len(at.selectbox)}, Metrics={len(at.metric)}")
        # Switch session to MATH-SESSION and check chronological caption order + Compare mode
        sess_sb = [sb for sb in at.selectbox if sb.label == "Select Video Session"][0]
        sess_sb.select("MATH-SESSION").run()
        assert not at.exception, f"Session switch raised exception: {at.exception}"
        import re
        card_times = []
        for c in at.caption:
            m = re.match(r"^\*\*(\d+:\d+)\*\*\s+`G\d+", c.value)
            if m:
                mm, ss = m.group(1).split(":")
                card_times.append(int(mm) * 60 + int(ss))
        assert len(card_times) > 0, "Expected rendered keyframe cards with timestamps"
        assert card_times == sorted(card_times), f"Cards not chronological! {card_times}"
        print(f"[CHRONO ORDER OK] Verified {len(card_times)} gallery cards strictly sorted: {card_times[:8]} ...")
        cmp_radio = [r for r in at.radio if r.label == "Inspection Mode"][0]
        cmp_radio.set_value("Compare Trained Models + Frozen E1 Side-by-Side").run()
        assert not at.exception, f"Compare mode raised exception: {at.exception}"
        print(f"[COMPARE MODE APPTEST OK] Compare mode on MATH-SESSION rendered cleanly! Tabs={len(at.tabs)}")
    except Exception as e:
        print(f"[APPTEST WARN] {type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()

