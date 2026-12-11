"""
Ungrouped Manual Keyframe Curator (Level 2 State & Level 3 Final Workflow).

Annotates Level 1 candidate frames directly in chronological order without
grouping (`grouping_runs.json` / `GroupingEngine`).
"""

import datetime
import io
import json
import os
import shutil
import zipfile
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from modules.image_cache import get_cached_thumbnail_b64, trigger_background_session_prefetch
from modules.l2.ungrouped_loader import list_l1_candidate_sessions, load_ungrouped_candidate_frames

DOMAIN_TYPES = [
    "Slides",
    "Math",
    "Coding",
]


def _normalize_domain_type(val: str) -> str:
    low = str(val or "").strip().lower()
    if "coding" in low:
        return "Coding"
    if "math" in low or "handwritten" in low:
        return "Math"
    return "Slides"

UNGROUPED_GT_FILENAME = "l2_2_ungrouped_ground_truth.csv"
UNGROUPED_META_FILENAME = "ungrouped_curation_meta.json"
UI_STATE_FILENAME = ".l2_ui_state.json"


def load_curator_ui_state(sessions_root: str = "sessions") -> Dict:
    path = os.path.join(sessions_root, UI_STATE_FILENAME)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_curator_ui_state(updates: Dict, sessions_root: str = "sessions") -> None:
    if not os.path.isdir(sessions_root):
        return
    state = load_curator_ui_state(sessions_root)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(state.get(k), dict):
            state[k].update(v)
        else:
            state[k] = v
    path = os.path.join(sessions_root, UI_STATE_FILENAME)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception:
        pass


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
    Falls back to legacy `l2_2_ground_truth.csv` if `l2_2_ungrouped_ground_truth.csv`
    does not exist yet, so previously curated sessions appear automatically.
    Unannotated frames are NOT present in the returned dict (never auto-labeled as Background).
    """
    csv_path = get_ungrouped_gt_csv_path(session_path)
    if not os.path.isfile(csv_path):
        legacy_path = os.path.join(session_path, "level2", "l2_2_ground_truth.csv")
        if not os.path.isfile(legacy_path):
            return {}
        csv_path = legacy_path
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
    sync_keyframe_role_folders(session_path, frames, gt_map)
    return csv_path


def sync_keyframe_role_folders(session_path: str, frames: List[Dict], gt_map: Dict[str, Dict]) -> None:
    """
    Sync `sessions/<session>/level2/final_keyframe/` and `state_keyframe/`
    with the currently annotated `final` and `state` frames.
    """
    l2_dir = os.path.join(session_path, "level2")
    final_dir = os.path.join(l2_dir, "final_keyframe")
    state_dir = os.path.join(l2_dir, "state_keyframe")
    os.makedirs(final_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)

    frame_lookup = {f["frame_filename"]: f["img_path"] for f in frames}
    expected_final = {fn for fn, ann in gt_map.items() if ann.get("role_type") == "final"}
    expected_state = {fn for fn, ann in gt_map.items() if ann.get("role_type") in ("state", "final")}

    for target_dir, expected in ((final_dir, expected_final), (state_dir, expected_state)):
        for existing in os.listdir(target_dir):
            if existing not in expected:
                p = os.path.join(target_dir, existing)
                if os.path.isfile(p):
                    os.remove(p)
        for fn in expected:
            src = frame_lookup.get(fn)
            dst = os.path.join(target_dir, fn)
            if src and os.path.isfile(src) and not os.path.isfile(dst):
                shutil.copy2(src, dst)


def reconcile_folders_and_gt(
    session_path: str,
    session_id: str,
    frames: List[Dict],
    domain_type: str,
    is_fully_reviewed: bool,
) -> Dict[str, Dict]:
    """
    Keep `state_keyframe/`, `final_keyframe/`, and `l2_2_ungrouped_ground_truth.csv`
    synchronized. If the keyframe folders already exist on disk, they act as the
    live source of truth so manual edits in File Explorer are reflected in the UI
    and persisted back to the CSV automatically.
    """
    valid_l1 = {f["frame_filename"] for f in frames}
    gt_map = load_ungrouped_ground_truth(session_path)

    l2_dir = os.path.join(session_path, "level2")
    final_dir = os.path.join(l2_dir, "final_keyframe")
    state_dir = os.path.join(l2_dir, "state_keyframe")
    folders_exist = os.path.isdir(final_dir) or os.path.isdir(state_dir)

    if not folders_exist:
        if gt_map:
            cleaned = {k: v for k, v in gt_map.items() if k in valid_l1}
            sync_keyframe_role_folders(session_path, frames, cleaned)
            return cleaned
        return {}

    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    final_files = (
        {
            fn for fn in os.listdir(final_dir)
            if fn in valid_l1 and fn.lower().endswith(valid_exts) and os.path.isfile(os.path.join(final_dir, fn))
        }
        if os.path.isdir(final_dir) else set()
    )
    state_files = (
        {
            fn for fn in os.listdir(state_dir)
            if fn in valid_l1 and fn.lower().endswith(valid_exts) and os.path.isfile(os.path.join(state_dir, fn))
        }
        if os.path.isdir(state_dir) else set()
    )

    reconciled: Dict[str, Dict] = {}
    now_iso = datetime.datetime.now().isoformat()
    changed = False

    # Preserve explicit background labels for valid L1 frames not in state/final folders
    for fn, ann in gt_map.items():
        if fn in valid_l1 and ann.get("role_type") == "background" and fn not in final_files and fn not in state_files:
            reconciled[fn] = ann
        elif fn not in valid_l1:
            changed = True

    for fn in state_files - final_files:
        prev = gt_map.get(fn, {})
        if prev.get("role_type") != "state":
            changed = True
        reconciled[fn] = {
            "role_type": "state",
            "is_keyframe": 1,
            "annotated_at": prev.get("annotated_at") or now_iso,
            "domain_type": prev.get("domain_type") or domain_type,
        }

    for fn in final_files:
        prev = gt_map.get(fn, {})
        if prev.get("role_type") != "final":
            changed = True
        if fn not in state_files:
            changed = True
        reconciled[fn] = {
            "role_type": "final",
            "is_keyframe": 1,
            "annotated_at": prev.get("annotated_at") or now_iso,
            "domain_type": prev.get("domain_type") or domain_type,
        }

    if set(reconciled.keys()) != set(gt_map.keys()):
        changed = True

    if changed or not os.path.isfile(get_ungrouped_gt_csv_path(session_path)):
        save_ungrouped_ground_truth(session_path, session_id, frames, reconciled, domain_type, is_fully_reviewed)
    else:
        sync_keyframe_role_folders(session_path, frames, reconciled)

    return reconciled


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


def render_ungrouped_keyframe_curator(forced_stage: Optional[str] = None) -> None:
    if forced_stage in ("2", "2.1"):
        st.markdown("### Level 2 — State-Frame Selector")
    elif forced_stage in ("3", "2.2"):
        st.markdown("### Level 3 — Final-Keyframe Selector")
    else:
        st.markdown("### Level 2 & Level 3: Manual Keyframe Curator")
    st.caption(
        "Direct chronological curation of Level 1 candidate frames (grouping-independent). "
        "Unannotated frames remain unlabeled until explicitly marked."
    )

    sessions_root = "sessions"
    valid_sessions = list_l1_candidate_sessions(sessions_root)
    if not valid_sessions:
        st.warning("No sessions with Level 1 candidate frames found in `sessions/`.")
        return

    ui_state = load_curator_ui_state(sessions_root)
    if "l2_ungrouped_sess" not in st.session_state:
        saved_sess = ui_state.get("selected_session")
        if saved_sess in valid_sessions:
            st.session_state["l2_ungrouped_sess"] = saved_sess

    reviewed_map = {
        s: bool(load_ungrouped_curation_meta(os.path.join(sessions_root, s)).get("is_fully_reviewed", False))
        for s in valid_sessions
    }

    col_s1, col_s2, col_s3 = st.columns([1.4, 1.4, 1.2])
    with col_s1:
        chosen_session = st.selectbox(
            "Select Session",
            valid_sessions,
            format_func=lambda s: f"✅ {s}" if reviewed_map.get(s) else s,
            key="l2_ungrouped_sess",
        )

    if ui_state.get("selected_session") != chosen_session:
        save_curator_ui_state({"selected_session": chosen_session}, sessions_root)

    session_path = os.path.join(sessions_root, chosen_session)
    frames = load_ungrouped_candidate_frames(session_path, session_id=chosen_session)
    if not frames:
        st.warning(f"No readable L1 candidate frames found for `{chosen_session}`.")
        return

    meta = load_ungrouped_curation_meta(session_path)
    norm_dom = _normalize_domain_type(meta.get("domain_type", DOMAIN_TYPES[0]))
    with col_s2:
        dom_idx = DOMAIN_TYPES.index(norm_dom)
        domain_type = st.selectbox("Domain Type", DOMAIN_TYPES, index=dom_idx, key=f"l2_ug_dom_{chosen_session}")
    with col_s3:
        is_fully_reviewed = st.checkbox(
            "Session Fully Reviewed",
            value=bool(meta.get("is_fully_reviewed", False)),
            key=f"l2_ug_rev_{chosen_session}",
            help="Check only when all candidate frames in this session have been reviewed.",
        )

    rev_changed = is_fully_reviewed != bool(meta.get("is_fully_reviewed", False))
    if domain_type != meta.get("domain_type") or rev_changed:
        save_ungrouped_curation_meta(session_path, domain_type, is_fully_reviewed)
        if rev_changed:
            st.rerun()

    gt_state_key = f"l2_ug_gt_{chosen_session}"
    gt_map: Dict[str, Dict] = reconcile_folders_and_gt(
        session_path, chosen_session, frames, domain_type, is_fully_reviewed
    )
    st.session_state[gt_state_key] = gt_map

    # Background thumbnail prefetch
    try:
        trigger_background_session_prefetch([f["img_path"] for f in frames[:60]])
    except Exception:
        pass

    if forced_stage in ("2", "2.1", "3", "2.2"):
        is_l21 = forced_stage in ("2", "2.1")
    else:
        stage_tab = st.radio(
            "Sequential Stage",
            [
                "Level 2 — State-Frame Selector",
                "Level 3 — Final-Keyframe Selector",
            ],
            index=0,
            horizontal=True,
            key=f"l2_stage_tab_{chosen_session}",
        )
        is_l21 = stage_tab.startswith("Level 2")

    # Stage-specific summary metrics
    n_total = len(frames)
    n_final = sum(1 for v in gt_map.values() if v.get("role_type") == "final")
    n_state = sum(1 for v in gt_map.values() if v.get("role_type") == "state")
    n_l21_state = n_final + n_state

    if is_l21:
        m1, m2, m3 = st.columns(3)
        m1.metric("L1 Candidates", n_total)
        m2.metric("State Frames", n_l21_state)
        m3.metric("Unmarked", n_total - n_l21_state)
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("L2 State Frames", n_l21_state)
        m2.metric("Final Keyframes", n_final)
        m3.metric("Not Final", n_state)

    stage_id = "2.1" if is_l21 else "2.2"
    stage_slot = f"{chosen_session}::{stage_id}"
    saved_views = ui_state.get("views", {}) if isinstance(ui_state.get("views"), dict) else {}

    if is_l21:
        stage_frames = frames
        n_l21_non = n_total - n_l21_state
        vf1, vf2, vf3 = st.columns(3)
        view_key = f"l21_view_{chosen_session}"
        if view_key not in st.session_state:
            saved_v = saved_views.get(stage_slot, "All L1 Frames")
            st.session_state[view_key] = "L2 State Frames" if saved_v == "L2.1 State Frames" else saved_v
        if vf1.button(f"All L1 Frames ({n_total})", key="l21_v_all", use_container_width=True,
                      type="primary" if st.session_state[view_key] == "All L1 Frames" else "secondary"):
            st.session_state[view_key] = "All L1 Frames"
            save_curator_ui_state({"views": {stage_slot: "All L1 Frames"}}, sessions_root)
            st.rerun()
        if vf2.button(f"L2 State Frames ({n_l21_state})", key="l21_v_st", use_container_width=True,
                      type="primary" if st.session_state[view_key] == "L2 State Frames" else "secondary"):
            st.session_state[view_key] = "L2 State Frames"
            save_curator_ui_state({"views": {stage_slot: "L2 State Frames"}}, sessions_root)
            st.rerun()
        if vf3.button(f"Non-State ({n_l21_non})", key="l21_v_non", use_container_width=True,
                      type="primary" if st.session_state[view_key] == "Non-State" else "secondary"):
            st.session_state[view_key] = "Non-State"
            save_curator_ui_state({"views": {stage_slot: "Non-State"}}, sessions_root)
            st.rerun()

        active_view = st.session_state[view_key]
        if active_view in ("L2 State Frames", "L2.1 State Frames"):
            filtered_frames = [f for f in stage_frames if gt_map.get(f["frame_filename"], {}).get("role_type") in ("state", "final")]
        elif active_view == "Non-State":
            filtered_frames = [f for f in stage_frames if gt_map.get(f["frame_filename"], {}).get("role_type") not in ("state", "final")]
        else:
            filtered_frames = stage_frames
    else:
        st.info(
            "**Level 3 (Final-Keyframe Selector):** Input = only the State frames selected in Level 2. "
            "Previously selected `Final` frames remain labeled `Final`."
        )
        stage_frames = [f for f in frames if gt_map.get(f["frame_filename"], {}).get("role_type") in ("state", "final")]
        vf1, vf2, vf3 = st.columns(3)
        view_key = f"l22_view_{chosen_session}"
        if view_key not in st.session_state:
            saved_v = saved_views.get(stage_slot, "All L2 State Frames")
            st.session_state[view_key] = "All L2 State Frames" if saved_v == "All L2.1 State Frames" else saved_v
        if vf1.button(f"All L2 State Frames ({len(stage_frames)})", key="l22_v_all", use_container_width=True,
                      type="primary" if st.session_state[view_key] == "All L2 State Frames" else "secondary"):
            st.session_state[view_key] = "All L2 State Frames"
            save_curator_ui_state({"views": {stage_slot: "All L2 State Frames"}}, sessions_root)
            st.rerun()
        if vf2.button(f"Final Keyframes ({n_final})", key="l22_v_fin", use_container_width=True,
                      type="primary" if st.session_state[view_key] == "Final Keyframes" else "secondary"):
            st.session_state[view_key] = "Final Keyframes"
            save_curator_ui_state({"views": {stage_slot: "Final Keyframes"}}, sessions_root)
            st.rerun()
        if vf3.button(f"State-Only ({n_state})", key="l22_v_st", use_container_width=True,
                      type="primary" if st.session_state[view_key] == "State-Only" else "secondary"):
            st.session_state[view_key] = "State-Only"
            save_curator_ui_state({"views": {stage_slot: "State-Only"}}, sessions_root)
            st.rerun()

        active_view = st.session_state[view_key]
        if active_view == "Final Keyframes":
            filtered_frames = [f for f in stage_frames if gt_map.get(f["frame_filename"], {}).get("role_type") == "final"]
        elif active_view == "State-Only":
            filtered_frames = [f for f in stage_frames if gt_map.get(f["frame_filename"], {}).get("role_type") == "state"]
        else:
            filtered_frames = stage_frames

    n_filtered = len(filtered_frames)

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

    # Slideshow players: Input Slideshow (with Mark/Selected) + Selected Output Slideshow
    from modules.slideshow_player import render_slideshow_button_and_player
    if is_l21:
        ss_in_key = f"l21_in_{chosen_session}"
        ss_out_key = f"l21_{chosen_session}"
        ss_in_frames = [
            {
                "img_path": f["img_path"],
                "label": f"{f['timestamp_str'] or '--:--'} | {f['frame_filename']}",
                "filename": f["frame_filename"],
            }
            for f in frames
        ]
        ss_out_frames = [
            {
                "img_path": f["img_path"],
                "label": f"{f['timestamp_str'] or '--:--'} | {f['frame_filename']}",
                "filename": f["frame_filename"],
            }
            for f in frames if gt_map.get(f["frame_filename"], {}).get("role_type") in ("state", "final")
        ]
        sel_l21_set = {fn for fn, ann in gt_map.items() if ann.get("role_type") in ("state", "final")}

        def _toggle_l21(fname: str) -> None:
            cur_r = gt_map.get(fname, {}).get("role_type", "unannotated")
            if cur_r in ("state", "final"):
                _set_role(fname, "clear" if cur_r == "state" else "state")
            else:
                _set_role(fname, "state")

        sb1, sb2 = st.columns(2)
        if sb1.button(f"▶ Play Input Slideshow ({len(ss_in_frames)})", key=f"btn_play_{ss_in_key}", disabled=(len(ss_in_frames) == 0), use_container_width=True):
            st.session_state[f"slideshow_open_{ss_out_key}"] = False
            st.session_state[f"slideshow_open_{ss_in_key}"] = True
            st.session_state[f"slideshow_cur_{ss_in_key}"] = 0
            st.session_state[f"slideshow_playing_{ss_in_key}"] = False
            st.rerun()
        if sb2.button(f"▶ Play Selected Slideshow ({len(ss_out_frames)})", key=f"btn_play_{ss_out_key}", disabled=(len(ss_out_frames) == 0), use_container_width=True):
            st.session_state[f"slideshow_open_{ss_in_key}"] = False
            st.session_state[f"slideshow_open_{ss_out_key}"] = True
            st.session_state[f"slideshow_cur_{ss_out_key}"] = 0
            st.session_state[f"slideshow_playing_{ss_out_key}"] = False
            st.rerun()

        render_slideshow_button_and_player(
            ss_in_frames,
            ss_in_key,
            title="Level 2 Input Slideshow (Mark State Frames)",
            allow_select=True,
            selected_filenames=sel_l21_set,
            on_toggle=_toggle_l21,
            select_label="Mark State",
            selected_label="✓ State Frame",
            badge_text="📌 STATE FRAME",
            render_button=False,
        )
        render_slideshow_button_and_player(
            ss_out_frames,
            ss_out_key,
            title="Level 2 State Frames Slideshow",
            render_button=False,
        )
    else:
        ss_in_key = f"l22_in_{chosen_session}"
        ss_out_key = f"l22_{chosen_session}"
        ss_in_frames = [
            {
                "img_path": f["img_path"],
                "label": f"{f['timestamp_str'] or '--:--'} | {f['frame_filename']}",
                "filename": f["frame_filename"],
            }
            for f in stage_frames
        ]
        ss_out_frames = [
            {
                "img_path": f["img_path"],
                "label": f"{f['timestamp_str'] or '--:--'} | {f['frame_filename']}",
                "filename": f["frame_filename"],
            }
            for f in frames if gt_map.get(f["frame_filename"], {}).get("role_type") == "final"
        ]
        sel_l22_set = {fn for fn, ann in gt_map.items() if ann.get("role_type") == "final"}

        def _toggle_l22(fname: str) -> None:
            cur_r = gt_map.get(fname, {}).get("role_type", "unannotated")
            _set_role(fname, "state" if cur_r == "final" else "final")

        sb1, sb2 = st.columns(2)
        if sb1.button(f"▶ Play Input Slideshow ({len(ss_in_frames)})", key=f"btn_play_{ss_in_key}", disabled=(len(ss_in_frames) == 0), use_container_width=True):
            st.session_state[f"slideshow_open_{ss_out_key}"] = False
            st.session_state[f"slideshow_open_{ss_in_key}"] = True
            st.session_state[f"slideshow_cur_{ss_in_key}"] = 0
            st.session_state[f"slideshow_playing_{ss_in_key}"] = False
            st.rerun()
        if sb2.button(f"▶ Play Selected Slideshow ({len(ss_out_frames)})", key=f"btn_play_{ss_out_key}", disabled=(len(ss_out_frames) == 0), use_container_width=True):
            st.session_state[f"slideshow_open_{ss_in_key}"] = False
            st.session_state[f"slideshow_open_{ss_out_key}"] = True
            st.session_state[f"slideshow_cur_{ss_out_key}"] = 0
            st.session_state[f"slideshow_playing_{ss_out_key}"] = False
            st.rerun()

        render_slideshow_button_and_player(
            ss_in_frames,
            ss_in_key,
            title="Level 3 Input Slideshow (Mark Final Keyframes)",
            allow_select=True,
            selected_filenames=sel_l22_set,
            on_toggle=_toggle_l22,
            select_label="Mark Final",
            selected_label="✓ Final Keyframe",
            badge_text="🏆 FINAL KEYFRAME",
            render_button=False,
        )
        render_slideshow_button_and_player(
            ss_out_frames,
            ss_out_key,
            title="Level 3 Final Keyframes Slideshow",
            render_button=False,
        )

    # Controls: Zoom, Page Size, Page (restored across browser refreshes)
    if "l2_ug_cols" not in st.session_state and int(ui_state.get("cols_per_row", 4)) in range(2, 7):
        st.session_state["l2_ug_cols"] = int(ui_state.get("cols_per_row", 4))
    if "l2_ug_psize" not in st.session_state and int(ui_state.get("page_size", 24)) in (12, 24, 48, 96):
        st.session_state["l2_ug_psize"] = int(ui_state.get("page_size", 24))

    c1, c2, c3 = st.columns([1, 1, 1.5])
    with c1:
        cols_per_row = st.slider("Grid Columns", min_value=2, max_value=6, value=4, key="l2_ug_cols")
    with c2:
        page_size = st.selectbox("Frames / Page", [12, 24, 48, 96], index=1, key="l2_ug_psize")

    if ui_state.get("cols_per_row") != cols_per_row or ui_state.get("page_size") != page_size:
        save_curator_ui_state({"cols_per_row": cols_per_row, "page_size": page_size}, sessions_root)

    total_pages = max(1, (n_filtered + page_size - 1) // page_size)
    page_state_key = f"l2_ug_page_val_{chosen_session}_{stage_id}"
    saved_pages = ui_state.get("pages", {}) if isinstance(ui_state.get("pages"), dict) else {}
    if page_state_key not in st.session_state:
        st.session_state[page_state_key] = int(saved_pages.get(stage_slot, 1))
    st.session_state[page_state_key] = max(1, min(total_pages, int(st.session_state[page_state_key])))
    page_num = st.session_state[page_state_key]
    if saved_pages.get(stage_slot) != page_num:
        save_curator_ui_state({"pages": {stage_slot: page_num}}, sessions_root)
    with c3:
        st.markdown(f"<div style='padding-top: 28px; font-weight: 600;'>Page {page_num} of {total_pages}</div>", unsafe_allow_html=True)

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
    if not filtered_frames:
        st.info(f"No frames in `{active_view}`.")
    start_i = (page_num - 1) * page_size
    end_i = min(n_filtered, start_i + page_size)
    page_frames = filtered_frames[start_i:end_i]

    for row_start in range(0, len(page_frames), cols_per_row):
        row_items = page_frames[row_start:row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, item in zip(cols, row_items):
            fname = item["frame_filename"]
            role = gt_map.get(fname, {}).get("role_type", "unannotated")

            if is_l21:
                is_selected = role in ("state", "final")
                border_color = "#f59e0b" if is_selected else "#2b2f36"
                glow = "0 0 14px rgba(245, 158, 11, 0.45)" if is_selected else "none"
                if is_selected:
                    pill_html = "<span style='background:#f59e0b;color:#111;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:700;'>📌 STATE FRAME</span>"
                else:
                    pill_html = "<span style='color:#9ca3af;font-size:11px;'>Unmarked</span>"
            else:
                is_selected = (role == "final")
                border_color = "#10b981" if is_selected else "#2b2f36"
                glow = "0 0 14px rgba(16, 185, 129, 0.45)" if is_selected else "none"
                if is_selected:
                    pill_html = "<span style='background:#10b981;color:#fff;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:700;'>🏆 FINAL KEYFRAME</span>"
                else:
                    pill_html = "<span style='color:#9ca3af;font-size:11px;'>Unmarked</span>"

            with col:
                thumb = _get_image_b64(item["img_path"], max_dim=None)
                img_html = f"<img src='{thumb}' style='width:100%;display:block;border-radius:4px;margin-top:6px;'/>" if thumb else ""
                st.markdown(
                    f"<div style='border:2px solid {border_color};box-shadow:{glow};"
                    f"border-radius:8px;padding:8px;background:#111418;margin-bottom:6px;'>"
                    f"<div>{pill_html}</div>{img_html}</div>",
                    unsafe_allow_html=True,
                )
                ts_disp = item["timestamp_str"] or "--:--"
                st.caption(f"{ts_disp} | {fname}")

                if is_l21:
                    b1, b2 = st.columns(2)
                    if b1.button("Open", key=f"ug_z_{fname}", use_container_width=True):
                        st.session_state[lb_key] = item["chronological_idx"]
                        st.rerun()
                    is_marked_l21 = role in ("state", "final")
                    if b2.button(
                        "Selected" if is_marked_l21 else "Mark",
                        key=f"ug_m21_{fname}",
                        type="primary" if is_marked_l21 else "secondary",
                        use_container_width=True,
                    ):
                        if is_marked_l21:
                            # Preserve Final label if already Final, or unmark State
                            _set_role(fname, "clear" if role == "state" else "state")
                        else:
                            _set_role(fname, "state")
                        st.rerun()
                else:
                    b1, b2 = st.columns(2)
                    if b1.button("Open", key=f"ug_z_{fname}", use_container_width=True):
                        st.session_state[lb_key] = item["chronological_idx"]
                        st.rerun()
                    is_marked_l22 = (role == "final")
                    if b2.button(
                        "Selected" if is_marked_l22 else "Mark",
                        key=f"ug_m22_{fname}",
                        type="primary" if is_marked_l22 else "secondary",
                        use_container_width=True,
                    ):
                        _set_role(fname, "state" if is_marked_l22 else "final")
                        st.rerun()

    # Bottom Pagination Bar (Prev | Page | Next)
    st.markdown("---")
    sel_key = f"ug_page_bot_sel_{chosen_session}_{'21' if is_l21 else '22'}"
    if sel_key not in st.session_state or st.session_state[sel_key] not in range(1, total_pages + 1):
        st.session_state[sel_key] = page_num

    def _go_prev():
        new_p = max(1, st.session_state[page_state_key] - 1)
        st.session_state[page_state_key] = new_p
        st.session_state[sel_key] = new_p
        save_curator_ui_state({"pages": {stage_slot: new_p}}, sessions_root)

    def _go_next():
        new_p = min(total_pages, st.session_state[page_state_key] + 1)
        st.session_state[page_state_key] = new_p
        st.session_state[sel_key] = new_p
        save_curator_ui_state({"pages": {stage_slot: new_p}}, sessions_root)

    def _on_sel_page():
        new_p = int(st.session_state[sel_key])
        st.session_state[page_state_key] = new_p
        save_curator_ui_state({"pages": {stage_slot: new_p}}, sessions_root)

    _, p_prev, p_sel, p_next, _ = st.columns([2, 1, 1.2, 1, 2])
    with p_prev:
        st.button("Prev", key=f"ug_page_prev_{sel_key}", use_container_width=True, disabled=(page_num <= 1), on_click=_go_prev)
    with p_sel:
        st.selectbox(
            "Page",
            list(range(1, total_pages + 1)),
            key=sel_key,
            label_visibility="collapsed",
            on_change=_on_sel_page,
        )
    with p_next:
        st.button("Next", key=f"ug_page_next_{sel_key}", use_container_width=True, disabled=(page_num >= total_pages), on_click=_go_next)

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

