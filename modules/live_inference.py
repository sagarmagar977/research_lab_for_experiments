"""
Phase 4: End-to-End Live Inference Mode & Persistent Session History.

Pipeline:
  Video (upload or local path) -> original_frames/ (cv2.VideoCapture at N FPS)
    -> L1 (candidate_frames/) -> L2 (state_keyframe/) -> L3 (final_keyframe/)
    -> Slideshow Preview + ZIP / Multi-Page PDF Export + Persistent History.
"""

import csv
import datetime
import io
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import streamlit as st
from PIL import Image

import modules.sequence_models  # noqa: F401  # ensure SequenceModelWrapper resolves in joblib.load
from modules.features.frame_cache import build_or_load_session_frame_cache
from modules.features.l2_extractor import L2FeatureExtractor
from modules.features.l3_extractor import L3FeatureExtractor
from modules.features.pairwise_utils import compute_thumb_ssim_dist

HISTORY_FILE = os.path.join("sessions", "live_inference_history.json")
BENCHMARK_CSV = os.path.join("reports", "phase3_benchmarks.csv")


def _load_benchmark_metrics() -> Dict[Tuple[str, str, str], Dict[str, float]]:
    """Map (level, model, scope) in lowercase to Phase 3 CV metrics."""
    metrics: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    if not os.path.isfile(BENCHMARK_CSV):
        return metrics
    try:
        with open(BENCHMARK_CSV, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = (
                    row["level"].strip().lower(),
                    row["model"].strip().lower(),
                    row["scope"].strip().lower(),
                )
                metrics[key] = {
                    "f2": float(row["f2"]),
                    "f1": float(row["f1"]),
                    "pr_auc": float(row["pr_auc"]),
                }
    except Exception:
        return {}
    return metrics


def _parse_model_key(filename: str) -> Optional[Tuple[str, str, str]]:
    stem = os.path.splitext(filename)[0].lower()
    parts = stem.split("_")
    if len(parts) >= 3:
        return parts[0], "_".join(parts[1:-1]), parts[-1]
    return None


def _load_history() -> List[Dict]:
    if not os.path.isfile(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_history(entries: List[Dict]) -> None:
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)


def _list_models(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith((".joblib", ".pkl"))
    )


def _filter_and_order_models(
    models: List[str],
    domain_type: str,
    filter_by_domain: bool,
    preferred_default: str,
    benchmarks: Dict[Tuple[str, str, str], Dict[str, float]],
) -> Tuple[List[str], int]:
    if not models:
        return [], 0
    dom_lower = domain_type.lower()
    dom_suffix = f"_{dom_lower}.joblib"
    if filter_by_domain:
        subset = [m for m in models if m.lower().endswith(dom_suffix) or m.lower().endswith("_combined.joblib")]
        pool = subset if subset else list(models)
    else:
        pool = list(models)

    def _sort_key(name: str) -> Tuple[int, float, str]:
        low = name.lower()
        if low.endswith(dom_suffix):
            tier = 0
        elif low.endswith("_combined.joblib"):
            tier = 1
        else:
            tier = 2
        key = _parse_model_key(name)
        f2 = benchmarks.get(key, {}).get("f2", -1.0) if key else -1.0
        return (tier, -f2, low)

    ordered = sorted(pool, key=_sort_key)
    default_idx = 0 if benchmarks else (ordered.index(preferred_default) if preferred_default in ordered else 0)
    return ordered, default_idx


def _extract_video_frames(video_path: str, out_dir: str, target_fps: float = 1.0) -> int:
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / max(0.1, target_fps))))
    idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            sec = int(round(idx / max(1e-6, src_fps)))
            fname = f"frame_{sec:04d}.jpg"
            cv2.imwrite(os.path.join(out_dir, fname), frame)
            saved += 1
        idx += 1
    cap.release()
    return saved


def _run_l1_ssims(orig_dir: str, cand_dir: str, identical_dir: str, ssim_diff_thresh: float = 0.015) -> int:
    """Lightweight L1 duplicate filter (or fallback when no L1 classifier is selected)."""
    os.makedirs(cand_dir, exist_ok=True)
    os.makedirs(identical_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(orig_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    prev_thumb = None
    kept = 0
    for fn in files:
        src = os.path.join(orig_dir, fn)
        img = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        thumb = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA)
        if prev_thumb is None or compute_thumb_ssim_dist(prev_thumb, thumb) >= ssim_diff_thresh:
            shutil.copy2(src, os.path.join(cand_dir, fn))
            prev_thumb = thumb
            kept += 1
        else:
            shutil.copy2(src, os.path.join(identical_dir, fn))
    return kept


def _build_zip_bytes(img_dir: str, filenames: List[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in filenames:
            p = os.path.join(img_dir, fn)
            if os.path.isfile(p):
                zf.write(p, arcname=fn)
    return buf.getvalue()


def _build_pdf_bytes(img_dir: str, filenames: List[str]) -> Optional[bytes]:
    pil_imgs = []
    for fn in filenames:
        p = os.path.join(img_dir, fn)
        if os.path.isfile(p):
            pil_imgs.append(Image.open(p).convert("RGB"))
    if not pil_imgs:
        return None
    buf = io.BytesIO()
    pil_imgs[0].save(buf, format="PDF", save_all=True, append_images=pil_imgs[1:])
    return buf.getvalue()


def render_live_inference():
    st.markdown("### 🎬 End-to-End Live Inference (`Video → L1 → L2 → L3`)")
    st.caption("Upload or point to a lecture video, run the hierarchical pipeline, preview keyframes, and export ZIP / PDF.")

    tab_run, tab_hist = st.tabs(["🚀 Run Pipeline", "📜 Session History"])

    with tab_run:
        col_v1, col_v2 = st.columns([2, 1])
        with col_v1:
            input_src = st.radio("Video Source", ["Upload Video", "Local Video Path"], horizontal=True, key="live_vid_src")
            uploaded_vid = None
            local_vid_path = ""
            if input_src == "Upload Video":
                uploaded_vid = st.file_uploader("Upload Lecture Video", type=["mp4", "mkv", "avi", "mov"], key="live_vid_up")
            else:
                local_vid_path = st.text_input("Local Video Path", placeholder=r"Z:\videos\lecture.mp4", key="live_vid_local")
        with col_v2:
            extract_fps = st.number_input("Extraction FPS", min_value=0.2, max_value=5.0, value=1.0, step=0.5, key="live_fps")
            domain_type = st.selectbox("Domain Type", ["Slides", "Math", "Coding"], key="live_domain")
            run_name = st.text_input(
                "Session Name",
                value=f"live_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}",
                key="live_sess_name",
            )

        st.markdown("#### Stage Models & Thresholds")
        filter_dom = st.checkbox(
            f"Filter L2/L3 list to Combined + {domain_type} only",
            value=False,
            key="live_filter_dom",
        )
        l1_models = ["Builtin SSIM Transition Filter"] + _list_models("L1_models")
        l2_raw = _list_models("L2_models")
        l3_raw = _list_models("L3_models")
        benchmarks = _load_benchmark_metrics()
        l2_models, l2_default_idx = _filter_and_order_models(
            l2_raw, domain_type, filter_dom, "l2_randomforest_combined.joblib", benchmarks
        )
        l3_models, l3_default_idx = _filter_and_order_models(
            l3_raw, domain_type, filter_dom, "l3_randomforest_combined.joblib", benchmarks
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            sel_l1 = st.selectbox("L1 Model", l1_models, key="live_l1_model")
            l1_thresh = st.slider("L1 SSIM Diff Threshold", 0.005, 0.10, 0.015, 0.005, key="live_l1_th")
        with c2:
            sel_l2 = st.selectbox(
                "L2 Model",
                l2_models if l2_models else ["No L2_models/*.joblib found"],
                index=l2_default_idx,
                key="live_l2_model",
            )
            l2_thresh = st.slider("L2 State Threshold (0 = model default)", 0.0, 0.95, 0.0, 0.05, key="live_l2_th")
        with c3:
            sel_l3 = st.selectbox(
                "L3 Model",
                l3_models if l3_models else ["No L3_models/*.joblib found"],
                index=l3_default_idx,
                key="live_l3_model",
            )
            l3_thresh = st.slider("L3 Final Threshold (0 = model default)", 0.0, 0.95, 0.0, 0.05, key="live_l3_th")

        if st.button("▶ Run End-to-End Inference", type="primary", use_container_width=True):
            if not l2_models or not l3_models:
                st.error("Train and save models in `L2_models/` and `L3_models/` first (`scripts/run_phase3_training.py`).")
                return

            sess_dir = os.path.join("sessions", run_name.strip())
            orig_dir = os.path.join(sess_dir, "original_frames")
            cand_dir = os.path.join(sess_dir, "candidate_frames")
            ident_dir = os.path.join(sess_dir, "identical_frames")
            state_dir = os.path.join(sess_dir, "state_keyframe")
            final_dir = os.path.join(sess_dir, "final_keyframe")
            for d in (orig_dir, cand_dir, ident_dir, state_dir, final_dir):
                os.makedirs(d, exist_ok=True)

            if uploaded_vid is not None:
                vid_tmp = os.path.join(sess_dir, uploaded_vid.name)
                with open(vid_tmp, "wb") as f:
                    f.write(uploaded_vid.getbuffer())
                vid_path = vid_tmp
                vid_name = uploaded_vid.name
            elif local_vid_path and os.path.isfile(local_vid_path):
                vid_path = local_vid_path
                vid_name = os.path.basename(local_vid_path)
            else:
                st.warning("Provide a valid video file or path.")
                return

            with st.status("Running L1 → L2 → L3 pipeline...", expanded=True) as status:
                n_raw = _extract_video_frames(vid_path, orig_dir, target_fps=float(extract_fps))
                st.write(f"1. Extracted **{n_raw}** raw frames at {extract_fps} FPS.")

                n_l1 = _run_l1_ssims(orig_dir, cand_dir, ident_dir, ssim_diff_thresh=float(l1_thresh))
                st.write(f"2. L1 retained **{n_l1}** candidate frames.")

                cache_bundle = build_or_load_session_frame_cache(sess_dir, session_id=run_name.strip())
                df_l2 = L2FeatureExtractor.extract_session(cache_bundle, domain_type=domain_type, gt_map=None)

                l2_bundle = joblib.load(os.path.join("L2_models", sel_l2))
                th_l2 = float(l2_thresh) if l2_thresh > 0 else float(l2_bundle["threshold"])
                state_fns: List[str] = []
                if not df_l2.empty:
                    l2_probs = l2_bundle["model"].predict_proba(df_l2[l2_bundle["features"]].values.astype(np.float32))[:, 1]
                    state_fns = [fn for fn, p in zip(df_l2["frame_filename"].tolist(), l2_probs) if p >= th_l2]
                    for fn in state_fns:
                        shutil.copy2(os.path.join(cand_dir, fn), os.path.join(state_dir, fn))
                st.write(f"3. L2 ({sel_l2} @ {th_l2:.2f}) selected **{len(state_fns)}** state frames.")

                final_fns: List[str] = []
                l3_bundle = joblib.load(os.path.join("L3_models", sel_l3))
                th_l3 = float(l3_thresh) if l3_thresh > 0 else float(l3_bundle["threshold"])
                if state_fns:
                    df_l3 = L3FeatureExtractor.extract_session(cache_bundle, state_fns, domain_type=domain_type, gt_map=None)
                    if not df_l3.empty:
                        l3_probs = l3_bundle["model"].predict_proba(df_l3[l3_bundle["features"]].values.astype(np.float32))[:, 1]
                        final_fns = [fn for fn, p in zip(df_l3["frame_filename"].tolist(), l3_probs) if p >= th_l3]
                        for fn in final_fns:
                            shutil.copy2(os.path.join(cand_dir, fn), os.path.join(final_dir, fn))
                st.write(f"4. L3 ({sel_l3} @ {th_l3:.2f}) selected **{len(final_fns)}** final keyframes.")
                status.update(label="Pipeline Complete", state="complete")

            history = _load_history()
            history.insert(0, {
                "session_name": run_name.strip(),
                "video_name": vid_name,
                "fps": float(extract_fps),
                "domain_type": domain_type,
                "models_used": {"L1": sel_l1, "L2": sel_l2, "L3": sel_l3},
                "thresholds": {"L1": float(l1_thresh), "L2": th_l2, "L3": th_l3},
                "stage_counts": {"raw": n_raw, "l1": n_l1, "l2": len(state_fns), "l3": len(final_fns)},
                "timestamp": datetime.datetime.now().isoformat(),
            })
            _save_history(history)
            st.session_state["live_active_session"] = run_name.strip()

        active_sess = st.session_state.get("live_active_session")
        if active_sess:
            _render_session_output(active_sess)

    with tab_hist:
        history = _load_history()
        if not history:
            st.info("No Live Inference runs recorded yet.")
        else:
            for idx, item in enumerate(history):
                sc = item.get("stage_counts", {})
                cols = st.columns([3, 2, 1])
                cols[0].markdown(f"**{item['session_name']}** (`{item['video_name']}`, {item['fps']} FPS, {item.get('domain_type','')})")
                cols[1].markdown(f"`Raw:{sc.get('raw',0)} → L1:{sc.get('l1',0)} → L2:{sc.get('l2',0)} → L3:{sc.get('l3',0)}`")
                if cols[2].button("Open", key=f"hist_open_{idx}"):
                    st.session_state["live_active_session"] = item["session_name"]
                    st.rerun()


def _render_session_output(session_name: str) -> None:
    final_dir = os.path.join("sessions", session_name, "final_keyframe")
    if not os.path.isdir(final_dir):
        return
    finals = sorted(f for f in os.listdir(final_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    st.markdown(f"#### Final Keyframes: `{session_name}` ({len(finals)} frames)")
    if not finals:
        st.info("No final keyframes selected for this run.")
        return

    c_dl1, c_dl2 = st.columns(2)
    c_dl1.download_button(
        "⬇ Download ZIP",
        data=_build_zip_bytes(final_dir, finals),
        file_name=f"{session_name}_final_keyframes.zip",
        mime="application/zip",
        use_container_width=True,
    )
    pdf_bytes = _build_pdf_bytes(final_dir, finals)
    if pdf_bytes:
        c_dl2.download_button(
            "⬇ Download Multi-Page PDF",
            data=pdf_bytes,
            file_name=f"{session_name}_final_keyframes.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    cols = st.columns(3)
    for idx, fn in enumerate(finals):
        with cols[idx % 3]:
            st.image(os.path.join(final_dir, fn), caption=fn, use_container_width=True)

