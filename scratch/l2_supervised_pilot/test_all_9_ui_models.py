import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)

from modules.l2_supervised_pilot_lab import (
    MODEL_REGIMES,
    VISUAL_ARCH_META,
    _apply_decision_rule,
    _cached_session_bundle,
    _get_available_architectures,
    _parse_regime_to_ckpt,
    _run_checkpoint_inference,
    _run_visual_checkpoint_inference,
)
from modules.l2.quality_cache import resolve_candidate_image_dir
import joblib


def main():
    avail = _get_available_architectures()
    expected = ["GRU", "LSTM", "XGBoost", "CNN", "ViT", "ViT + GRU", "ViT + LSTM", "CNN + GRU", "CNN + LSTM"]
    print(f"[ARCH CHECK] available={avail}")
    assert avail == expected, f"Expected all 9 archs, got {avail}"

    # 1. Test ALL 12 visual/hybrid checkpoints live on unseen 'streamlit-session'
    unseen_sess = "streamlit-session"
    part_label = "A2: Improved Asymmetric (Default)"
    bundle = _cached_session_bundle(unseen_sess, part_label)
    assert bundle is not None, "Missing streamlit-session bundle"
    df_feat, _, e1_set, _ = bundle
    cand_dir = resolve_candidate_image_dir(os.path.join("sessions", unseen_sess))
    print(f"[UNSEEN SESSION] {unseen_sess}: frames={len(df_feat)}, groups={df_feat['group_id'].nunique()}, E1_K={len(e1_set)}")

    for arch in ["CNN", "ViT", "ViT + GRU", "ViT + LSTM", "CNN + GRU", "CNN + LSTM"]:
        for reg in MODEL_REGIMES[arch]:
            tag, _, ckpt_path, loso_csv = _parse_regime_to_ckpt(arch, reg, "3cls")
            assert ckpt_path.exists() and Path(loso_csv).exists(), f"Missing files for {tag}"
            t0 = time.time()
            pred_df = _run_visual_checkpoint_inference(df_feat, unseen_sess, cand_dir, ckpt_path)
            dt_ms = (time.time() - t0) * 1000.0
            assert len(pred_df) == len(df_feat)
            prob_sum = pred_df["prob_state"] + pred_df["prob_final"]
            assert np.allclose(pred_df["prob_kf"].values, prob_sum.values, atol=1e-4)
            assert np.all((pred_df["prob_kf"].values >= 0.0) & (pred_df["prob_kf"].values <= 1.0001))
            sel_mask, roles = _apply_decision_rule(pred_df, "3cls", "Top-K Budget (Rank by P(keyframe))", 0.50, len(e1_set))
            sel_argmax, _ = _apply_decision_rule(pred_df, "3cls", "3-Class Argmax (Default Classifier)", 0.50, len(e1_set))
            print(
                f"  [LIVE OK] {tag:22s} | {dt_ms:6.1f} ms | K_topk={int(sel_mask.sum()):3d} | "
                f"K_argmax={int(sel_argmax.sum()):3d} (S={int((roles=='state').sum())}, F={int((roles=='final').sum())})"
            )

    # 2. Verify existing tabular/sequence baselines still run cleanly on unseen session
    preprocs = joblib.load("scratch/l2_supervised_pilot/preprocessors.joblib")
    _, vit_mat, _, _ = bundle
    for arch_t, reg_t, tk in [
        ("XGBoost", MODEL_REGIMES["XGBoost"][0], "bin"),
        ("GRU", MODEL_REGIMES["GRU"][0], "3cls"),
        ("LSTM", MODEL_REGIMES["LSTM"][1], "3cls"),
    ]:
        tag_t, fcfg_t, cp_t, _ = _parse_regime_to_ckpt(arch_t, reg_t, tk)
        pdf_t = _run_checkpoint_inference(df_feat, vit_mat, preprocs, arch_t, fcfg_t, cp_t, tk)
        assert len(pdf_t) == len(df_feat)
        print(f"  [TABULAR/RNN OK] {tag_t}_{tk}: mean prob_kf={pdf_t['prob_kf'].mean():.3f}")

    # 3. Verify LOSO CSV mapping on MATH-SESSION + chronological gallery sort check
    math_bundle = _cached_session_bundle("MATH-SESSION", part_label)
    df_math, _, _, _ = math_bundle
    for arch in ["CNN + GRU", "ViT + GRU"]:
        tag, _, _, loso_csv = _parse_regime_to_ckpt(arch, MODEL_REGIMES[arch][0], "3cls")
        vdf = pd.read_csv(loso_csv)
        s_math = vdf[vdf["session"] == "MATH-SESSION"].set_index("filename")
        mapped_kf = [float(s_math.loc[fn, "prob_kf"]) for fn in df_math["filename"]]
        assert len(mapped_kf) == len(df_math)
        print(f"  [LOSO CSV OK] {tag} MATH-SESSION rows={len(mapped_kf)}")

    # 4. Headless Streamlit AppTest navigation & visual/hybrid UI switches
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"App startup exception: {at.exception}"

    # Navigate to L2.2 Supervised Pilot if not already active from user_settings.json
    nav = next(sb for sb in at.sidebar.selectbox if sb.label == "Select Lab Module")
    if nav.value != "L2.2 Supervised Pilot":
        nav.set_value("L2.2 Supervised Pilot").run()
    assert not at.exception, f"Navigation exception: {at.exception}"

    # Ensure streamlit-session is active for live image tests
    sess_sb = next(sb for sb in at.selectbox if sb.label == "Select Video Session")
    if sess_sb.value != "streamlit-session":
        sess_sb.set_value("streamlit-session").run()
    assert not at.exception, f"Switch session streamlit-session failed: {at.exception}"

    # Switch Model Architecture -> ViT + GRU, CNN + LSTM, CNN, ViT
    for test_arch in ["ViT + GRU", "CNN + LSTM", "CNN", "ViT"]:
        arch_sb = next(sb for sb in at.selectbox if sb.label == "Model Architecture")
        arch_sb.set_value(test_arch).run()
        assert not at.exception, f"UI switch to {test_arch} failed: {at.exception}"
        print(f"  [APPTEST OK] Selected architecture '{test_arch}' with 0 exceptions")

    # Test Held-Out LOSO mode on MATH-SESSION with ViT + GRU
    sess_sb = next(sb for sb in at.selectbox if sb.label == "Select Video Session")
    sess_sb.set_value("MATH-SESSION").run()
    assert not at.exception, f"Switch session MATH-SESSION failed: {at.exception}"
    src_sb = next(sb for sb in at.selectbox if sb.label == "Prediction Source")
    src_sb.set_value("Honest Held-Out LOSO (Out-of-Fold Precomputed)").run()
    assert not at.exception, f"Held-Out LOSO visual switch failed: {at.exception}"
    print("  [APPTEST OK] MATH-SESSION Held-Out LOSO visual mode rendered with 0 exceptions")

    # Test Compare Trained Models + Frozen E1 Side-by-Side (single group scope for fast cool check)
    wf_rad = next(r for r in at.radio if r.label == "Inspection Mode")
    wf_rad.set_value("Compare Trained Models + Frozen E1 Side-by-Side").run()
    assert not at.exception, f"Compare mode failed: {at.exception}"
    print("  [APPTEST OK] Compare Trained Models + Frozen E1 Side-by-Side rendered with 0 exceptions")

    print("ALL 9 ARCHITECTURES & UI VALIDATION PASSED CLEANLY.")


if __name__ == "__main__":
    main()

