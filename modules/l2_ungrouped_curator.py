"""
Ungrouped Manual Keyframe Curator (Main Level 2 Workflow).

Annotates Level 1 candidate frames directly in chronological order without
requiring Level 2.1 grouping (`grouping_runs.json`) or `GroupingEngine`.
"""

import datetime
import io
import json
import os
import zipfile
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from modules.image_cache import get_cached_thumbnail_b64, trigger_background_session_prefetch
from modules.l2.ungrouped_loader import list_l1_candidate_sessions, load_ungrouped_candidate_frames

DOMAIN_TYPES = [
    "Slides",
    "Slides with annotations",
    "Coding demonstrations",
    "Mathematics and handwritten mathematics",
    "Handwritten notes",
    "Motion graphics and animated instructional content",
]

UNGROUPED_GT_FILENAME = "l2_2_ungrouped_ground_truth.csv"
UNGROUPED_META_FILENAME = "ungrouped_curation_meta.json"


def _get_image_b64(path: str, max_dim: Optional[int] = None) -> Optional[str]:
    b64 = get_cached_thumbnail_b64(path, max_dim=max_dim)
    if b64 and not b64.startswith("data:"):
        return f"data:image/jpeg;base64,{b64}"
    return b64


def get_ungrouped_gt_csv_path(session_path: str) -> str:
    l2_dir = os.path.join(session_path, "level2")
    os.makedirs(l2_dir, exist_ok=True)
    return os.path.join(l2_dir, UNGROUPED_GT_FILENAME)


def get_ungrouped_meta_path(session_path: str) -> str:
    l2_dir = os.path.join(session_path, "level2")
    os.makedirs(l2_dir, exist_ok=True)
    return os.path.join(l2_dir, UNGROUPED_META_FILENAME)


def load_ungrouped_curation_meta(session_path: str) -> Dict:
    meta_path = get_ungrouped_meta_path(session_path)
    default_meta = {
        "domain_type": DOMAIN_TYPES[0],
        "is_fully_reviewed": False,
        "updated_at": None,
    }
    if not os.path.isfile(meta_path):
        return default_meta
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            default_meta.update(data)
    except Exception:
        pass
    return default_meta


def save_ungrouped_curation_meta(session_path: str, domain_type: str, is_fully_reviewed: bool) -> None:
    meta_path = get_ungrouped_meta_path(session_path)
    payload = {
        "domain_type": domain_type,
        "is_fully_reviewed": bool(is_fully_reviewed),
        "updated_at": datetime.datetime.now().isoformat(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_ungrouped_ground_truth(session_path: str) -> Dict[str, Dict]:
    """
    Load ungrouped human annotations keyed by `frame_filename`.
    Unannotated frames are NOT present in the returned dict (never auto-labeled as Background).
    """
    csv_path = get_ungrouped_gt_csv_path(session_path)
    if not os.path.isfile(csv_path):
        return {}
    try:
        df = pd.read_csv(csv_path)
        out: Dict[str, Dict] = {}
        for _, row in df.iterrows():
            fname = str(row.get("frame_filename", "")).strip()
            if not fname:
                continue
            role = str(row.get("role_type", "background")).strip().lower()
            if role not in ("final", "state", "background"):
                role = "background"
            out[fname] = {
                "role_type": role,
                "is_keyframe": int(row.get("is_keyframe", 1 if role in ("final", "state") else 0)),
                "annotated_at": str(row.get("annotated_at", "")),
                "domain_type": str(row.get("domain_type", DOMAIN_TYPES[0])),
            }
        return out
    except Exception:
        return {}


def save_ungrouped_ground_truth(
    session_path: str,
    session_id: str,
    frames: List[Dict],
    gt_map: Dict[str, Dict],
    domain_type: str,
    is_fully_reviewed: bool,
) -> str:
    """
    Persist annotated frames to `sessions/<session>/level2/l2_2_ungrouped_ground_truth.csv`.
    CRITICAL: Only frames explicitly present in `gt_map` are written; unannotated frames
    are NOT automatically labeled as Background.
    """
    csv_path = get_ungrouped_gt_csv_path(session_path)
    rows = []
    for f in frames:
        fname = f["frame_filename"]
        if fname not in gt_map:
            continue
        ann = gt_map[fname]
        role = ann.get("role_type", "background")
        is_kf = 1 if role in ("final", "state") else 0
        rows.append({
            "session_id": session_id,
            "frame_id": f["frame_id"],
            "frame_filename": fname,
            "timestamp_sec": f["timestamp_sec"],
            "timestamp_str": f["timestamp_str"],
            "chronological_idx": f["chronological_idx"],
            "domain_type": domain_type,
            "is_keyframe": is_kf,
            "role_type": role,
            "annotation_source": "manual_ungrouped_curator",
            "annotated_at": ann.get("annotated_at") or datetime.datetime.now().isoformat(),
            "group_id": None,
            "is_fully_reviewed": bool(is_fully_reviewed),
            "feature_version": "",
        })

    cols = [
        "session_id", "frame_id", "frame_filename", "timestamp_sec", "timestamp_str",
        "chronological_idx", "domain_type", "is_keyframe", "role_type",
        "annotation_source", "annotated_at", "group_id", "is_fully_reviewed", "feature_version",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(csv_path, index=False)
    save_ungrouped_curation_meta(session_path, domain_type, is_fully_reviewed)
    return csv_path


def _create_ungrouped_export_zip(
    session_id: str,
    frames: List[Dict],
    gt_map: Dict[str, Dict],
    csv_path: str,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if os.path.isfile(csv_path):
            zf.write(csv_path, arcname=UNGROUPED_GT_FILENAME)
        for f in frames:
            fname = f["frame_filename"]
            if fname not in gt_map:
                continue
            role = gt_map[fname].get("role_type")
            if role in ("final", "state") and os.path.isfile(f["img_path"]):
                zf.write(f["img_path"], arcname=f"keyframes_{role}/{fname}")
    buf.seek(0)
    return buf.getvalue()


def render_ungrouped_keyframe_curator() -> None:
    st.markdown("### Main Level 2: Ungrouped Manual Keyframe Curator")
    st.caption(
        "Direct chronological curation of Level 1 candidate frames without Level 2.1 grouping. "
        "Unannotated frames remain unlabeled until explicitly marked."
    )

    sessions_root = "sessions"
    valid_sessions = list_l1_candidate_sessions(sessions_root)
    if not valid_sessions:
        st.warning("No sessions with Level 1 candidate frames found in `sessions/`.")
        return

    col_s1, col_s2, col_s3 = st.columns([1.4, 1.4, 1.2])
    with col_s1:
        chosen_session = st.selectbox("Select Session", valid_sessions, key="l2_ungrouped_sess")

    session_path = os.path.join(sessions_root, chosen_session)
    frames = load_ungrouped_candidate_frames(session_path, session_id=chosen_session)
    if not frames:
        st.warning(f"No readable L1 candidate frames found for `{chosen_session}`.")
        return

    meta = load_ungrouped_curation_meta(session_path)
    with col_s2:
        dom_idx = DOMAIN_TYPES.index(meta["domain_type"]) if meta["domain_type"] in DOMAIN_TYPES else 0
        domain_type = st.selectbox("Domain Type", DOMAIN_TYPES, index=dom_idx, key=f"l2_ug_dom_{chosen_session}")
    with col_s3:
        is_fully_reviewed = st.checkbox(
            "Session Fully Reviewed",
            value=bool(meta.get("is_fully_reviewed", False)),
            key=f"l2_ug_rev_{chosen_session}",
            help="Check only when all candidate frames in this session have been reviewed.",
        )

    if domain_type != meta.get("domain_type") or is_fully_reviewed != bool(meta.get("is_fully_reviewed", False)):
        save_ungrouped_curation_meta(session_path, domain_type, is_fully_reviewed)

    gt_state_key = f"l2_ug_gt_{chosen_session}"
    if gt_state_key not in st.session_state:
        st.session_state[gt_state_key] = load_ungrouped_ground_truth(session_path)
    gt_map: Dict[str, Dict] = st.session_state[gt_state_key]

    # Background thumbnail prefetch
    try:
        trigger_background_session_prefetch([f["img_path"] for f in frames[:60]])
    except Exception:
        pass

    # Summary metrics
    n_total = len(frames)
    n_final = sum(1 for v in gt_map.values() if v.get("role_type") == "final")
    n_state = sum(1 for v in gt_map.values() if v.get("role_type") == "state")
    n_bg = sum(1 for v in gt_map.values() if v.get("role_type") == "background")
    n_unannotated = n_total - len(gt_map)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("L1 Candidates", n_total)
    m2.metric("Final (F)", n_final)
    m3.metric("State (S)", n_state)
    m4.metric("Background (U)", n_bg)
    m5.metric("Unannotated", n_unannotated)

    # Controls: Zoom, Page Size, Page
    c1, c2, c3 = st.columns([1, 1, 1.5])
    with c1:
        cols_per_row = st.slider("Grid Columns", min_value=2, max_value=6, value=4, key="l2_ug_cols")
    with c2:
        page_size = st.selectbox("Frames / Page", [12, 24, 48, 96], index=1, key="l2_ug_psize")
    total_pages = max(1, (n_total + page_size - 1) // page_size)
    with c3:
        page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1, key="l2_ug_page")

    def _set_role(fname: str, role: str) -> None:
        if role == "clear":
            gt_map.pop(fname, None)
        else:
            gt_map[fname] = {
                "role_type": role,
                "is_keyframe": 1 if role in ("final", "state") else 0,
                "annotated_at": datetime.datetime.now().isoformat(),
                "domain_type": domain_type,
            }
        save_ungrouped_ground_truth(session_path, chosen_session, frames, gt_map, domain_type, is_fully_reviewed)

    # Lightbox view
    lb_key = f"l2_ug_lb_{chosen_session}"
    if lb_key in st.session_state and st.session_state[lb_key] is not None:
        lb_idx = max(0, min(n_total - 1, int(st.session_state[lb_key])))
        cur_f = frames[lb_idx]
        cur_role = gt_map.get(cur_f["frame_filename"], {}).get("role_type", "unannotated")
        st.markdown("---")
        st.markdown(f"**Lightbox [{lb_idx + 1}/{n_total}]** `{cur_f['frame_filename']}` | `t={cur_f['timestamp_str'] or 'N/A'}` | Label: **{cur_role.upper()}**")
        b64_full = _get_image_b64(cur_f["img_path"], max_dim=None)
        if b64_full:
            st.image(b64_full, use_container_width=True)
        bc1, bc2, bc3, bc4, bc5, bc6 = st.columns(6)
        if bc1.button("Prev (←)", key="ug_lb_prev"):
            st.session_state[lb_key] = max(0, lb_idx - 1)
            st.rerun()
        if bc2.button("Final (F)", key="ug_lb_f", type="primary"):
            _set_role(cur_f["frame_filename"], "final")
            st.rerun()
        if bc3.button("State (S)", key="ug_lb_s"):
            _set_role(cur_f["frame_filename"], "state")
            st.rerun()
        if bc4.button("BG (U)", key="ug_lb_u"):
            _set_role(cur_f["frame_filename"], "background")
            st.rerun()
        if bc5.button("Next (→)", key="ug_lb_next"):
            st.session_state[lb_key] = min(n_total - 1, lb_idx + 1)
            st.rerun()
        if bc6.button("Close (Esc)", key="ug_lb_close"):
            st.session_state[lb_key] = None
            st.rerun()

        components.html(
            """
            <script>
            document.addEventListener('keydown', function(e) {
                const btns = window.parent.document.querySelectorAll('button');
                const clickByText = (txt) => {
                    for (const b of btns) {
                        if (b.innerText && b.innerText.includes(txt)) { b.click(); break; }
                    }
                };
                if (e.key === 'f' || e.key === 'F') clickByText('Final (F)');
                else if (e.key === 's' || e.key === 'S') clickByText('State (S)');
                else if (e.key === 'u' || e.key === 'U') clickByText('BG (U)');
                else if (e.key === 'ArrowLeft') clickByText('Prev (←)');
                else if (e.key === 'ArrowRight') clickByText('Next (→)');
                else if (e.key === 'Escape') clickByText('Close (Esc)');
            }, {once: true});
            </script>
            """,
            height=0,
        )
        st.markdown("---")

    # Chronological Grid
    start_i = (page_num - 1) * page_size
    end_i = min(n_total, start_i + page_size)
    page_frames = frames[start_i:end_i]

    for row_start in range(0, len(page_frames), cols_per_row):
        row_items = page_frames[row_start:row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, item in zip(cols, row_items):
            fname = item["frame_filename"]
            role = gt_map.get(fname, {}).get("role_type", "unannotated")
            badge = {"final": "🟢 FINAL", "state": "🟡 STATE", "background": "⚪ BG"}.get(role, "⬜ UNLABELED")
            with col:
                st.caption(f"#{item['chronological_idx']} | {item['timestamp_str'] or fname[:14]} | {badge}")
                thumb = _get_image_b64(item["img_path"], max_dim=480)
                if thumb:
                    st.image(thumb, use_container_width=True)
                b1, b2, b3, b4 = st.columns(4)
                if b1.button("F", key=f"ug_f_{fname}", help="Final Keyframe"):
                    _set_role(fname, "final")
                    st.rerun()
                if b2.button("S", key=f"ug_s_{fname}", help="State Keyframe"):
                    _set_role(fname, "state")
                    st.rerun()
                if b3.button("U", key=f"ug_u_{fname}", help="Background"):
                    _set_role(fname, "background")
                    st.rerun()
                if b4.button("🔍", key=f"ug_z_{fname}", help="Lightbox"):
                    st.session_state[lb_key] = item["chronological_idx"]
                    st.rerun()

    # Export section
    st.markdown("---")
    csv_path = get_ungrouped_gt_csv_path(session_path)
    if st.button("Save & Prepare Export", key="ug_save_export"):
        saved_p = save_ungrouped_ground_truth(
            session_path, chosen_session, frames, gt_map, domain_type, is_fully_reviewed
        )
        st.success(f"Saved to `{saved_p}`")
    if os.path.isfile(csv_path):
        zip_bytes = _create_ungrouped_export_zip(chosen_session, frames, gt_map, csv_path)
        st.download_button(
            "Download Ungrouped GT ZIP",
            data=zip_bytes,
            file_name=f"{chosen_session}_ungrouped_gt.zip",
            mime="application/zip",
        )

