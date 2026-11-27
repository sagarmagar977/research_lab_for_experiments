import json
import os
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as tv_models
import xgboost as xgb
from PIL import Image
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

if "HF_HOME" in os.environ:
    _hf_drive = os.path.splitdrive(os.environ["HF_HOME"])[0]
    if _hf_drive and not os.path.exists(_hf_drive + "\\"):
        os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")

from transformers import ViTModel

from modules.image_cache import get_cached_thumbnail_b64
from modules.l2.feature_extractor import load_cached_features
from modules.l2.keyframe_selector import KeyframeSelectorL2_2, get_spatial_cells_16x16
from modules.l2.quality_cache import load_or_compute_quality_cache, resolve_candidate_image_dir

PILOT_DIR = Path("scratch/l2_supervised_pilot")
CKPT_DIR = PILOT_DIR / "checkpoints"
MODELS_ROOT = PILOT_DIR / "models"
PREPROC_PATH = PILOT_DIR / "preprocessors.joblib"
FEATURE_META_PATH = PILOT_DIR / "feature_meta.json"
LOSO_PREDS_PATH = PILOT_DIR / "frame_predictions.csv"

TRAINED_GT_SESSIONS = {
    "slides_AA",
    "linear_algebra_session",
    "matrix-sesson",
    "MATH-SESSION",
    "math_test_frames",
    "CODING_SESSION",
    "coding_test_frames_l1_curated",
}

VISUAL_ARCH_META = {
    "CNN": ("cnn", "Individual Frame Image (ResNet-18, 224x224)"),
    "ViT": ("vit", "Individual Frame Image (ViT-B/16 CLS, 224x224)"),
    "ViT + GRU": ("vit_gru", "Chronological Image Sequence per Group (ViT-B/16 + BiGRU)"),
    "ViT + LSTM": ("vit_lstm", "Chronological Image Sequence per Group (ViT-B/16 + BiLSTM)"),
    "CNN + GRU": ("cnn_gru", "Chronological Image Sequence per Group (ResNet-18 + BiGRU)"),
    "CNN + LSTM": ("cnn_lstm", "Chronological Image Sequence per Group (ResNet-18 + BiLSTM)"),
}

MODEL_REGIMES = {
    "GRU": [
        "BiDir + OfflineCompact (72d | Best Overall)",
        "BiDir + OfflinePlusViT16 (88d | Offline + ViT PCA16)",
        "BiDir + CausalCompact (46d Features + BiDir Seq)",
        "UniDir + CausalCompact (46d | Strictly Causal 0..t)",
        "UniDir + CausalPlusViT16 (62d | Causal + ViT PCA16)",
    ],
    "LSTM": [
        "BiDir + OfflineCompact (72d | Offline Sequence)",
        "BiDir + OfflinePlusViT16 (88d | Best K=254 Recall)",
        "BiDir + CausalCompact (46d Features + BiDir Seq)",
        "UniDir + CausalCompact (46d | Strictly Causal 0..t)",
        "UniDir + CausalPlusViT16 (62d | Causal + ViT PCA16)",
    ],
    "XGBoost": [
        "Frame + OfflineCompact (72d | Offline Tree)",
        "Frame + OfflinePlusViT16 (88d | Offline + ViT PCA16)",
        "Frame + CausalCompact (46d | Strictly Causal Tree)",
        "Frame + CausalPlusViT16 (62d | Causal + ViT PCA16)",
    ],
    "CNN": [
        "Frozen Backbone (Head Only | Best Standalone CNN F1)",
        "Partial Fine-Tuned (Layer4 + Head)",
    ],
    "ViT": [
        "Frozen Backbone (Head Only)",
        "Partial Fine-Tuned (Block11 + LayerNorm + Head)",
    ],
    "ViT + GRU": [
        "Frozen Backbone (Proj + BiGRU + Head | Best Visual Macro-F1)",
        "Partial Fine-Tuned (Block11 + BiGRU | Best Visual Final-F1)",
    ],
    "ViT + LSTM": [
        "Frozen Backbone (Proj + BiLSTM + Head)",
        "Partial Fine-Tuned (Block11 + BiLSTM)",
    ],
    "CNN + GRU": [
        "Frozen Backbone (Proj + BiGRU + Head | Best Visual K=126 F1)",
        "Partial Fine-Tuned (Layer4 + BiGRU)",
    ],
    "CNN + LSTM": [
        "Frozen Backbone (Proj + BiLSTM + Head | Best Visual K=254 & Coding)",
        "Partial Fine-Tuned (Layer4 + BiLSTM)",
    ],
}


class SeqKeyframeRNN(nn.Module):
    """Exact mirror of training architecture for checkpoint inference."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 32,
        out_dim: int = 1,
        rnn_type: str = "GRU",
        bidirectional: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.rnn_type = rnn_type
        self.bidirectional = bidirectional
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        rnn_cls = nn.GRU if rnn_type.upper() == "GRU" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        enc_dim = hidden_dim * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(enc_dim, out_dim),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        T_max = x.size(1)
        h = self.in_proj(x)
        packed = pack_padded_sequence(
            h, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out_packed, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(
            out_packed, batch_first=True, total_length=T_max
        )
        return self.head(out)


def _safe_float(v, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        fv = float(v)
        if np.isnan(fv) or np.isinf(fv):
            return default
        return fv
    except Exception:
        return default


def _vit_cos_sim(v1: Optional[np.ndarray], v2: Optional[np.ndarray]) -> float:
    if v1 is None or v2 is None:
        return 0.0
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return float(np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0))


def _get_image_b64_src(path: str, max_dim: int = 400) -> Optional[str]:
    b64 = get_cached_thumbnail_b64(path, max_dim=max_dim)
    if b64:
        return f"data:image/jpeg;base64,{b64}"
    return None


@st.cache_resource
def _load_preprocessors():
    if not PREPROC_PATH.exists():
        return None
    return joblib.load(PREPROC_PATH)


@st.cache_resource
def _load_feature_meta():
    if not FEATURE_META_PATH.exists():
        return None
    return json.loads(FEATURE_META_PATH.read_text(encoding="utf-8"))


@st.cache_data
def _load_loso_reference_df():
    if not LOSO_PREDS_PATH.exists():
        return None
    return pd.read_csv(LOSO_PREDS_PATH)


def _parse_regime_to_ckpt(arch: str, regime_label: str, task_key: str) -> Tuple[str, str, Path, str]:
    """
    Returns (ckpt_tag, feature_cfg_name, ckpt_path, loso_col_name).
    """
    if arch in VISUAL_ARCH_META:
        arch_dir, _ = VISUAL_ARCH_META[arch]
        variant = "frozen" if regime_label.startswith("Frozen") else "partial_ft"
        ckpt_tag = f"{arch_dir}_{variant}"
        ckpt_path = MODELS_ROOT / arch_dir / f"{ckpt_tag}_ui.pt"
        loso_csv = MODELS_ROOT / arch_dir / f"loso_{ckpt_tag}_preds.csv"
        return ckpt_tag, variant, ckpt_path, str(loso_csv)

    if "OfflinePlusViT16" in regime_label:
        feat_cfg = "OfflinePlusViT16"
    elif "OfflineCompact" in regime_label:
        feat_cfg = "OfflineCompact"
    elif "CausalPlusViT16" in regime_label:
        feat_cfg = "CausalPlusViT16"
    else:
        feat_cfg = "CausalCompact"

    if arch == "XGBoost":
        ckpt_tag = f"XGB_{feat_cfg}"
        ckpt_path = CKPT_DIR / f"{ckpt_tag}_{task_key}.json"
        loso_col = f"loso_prob_bin_XGB_{feat_cfg}" if task_key == "bin" else ""
        return ckpt_tag, feat_cfg, ckpt_path, loso_col

    direction = "Bi" if "BiDir" in regime_label else "Uni"
    ckpt_tag = f"{arch}_{direction}_{feat_cfg}"
    ckpt_path = CKPT_DIR / f"{ckpt_tag}_{task_key}.pt"
    if feat_cfg == "CausalCompact" and direction == "Bi":
        loso_col = f"loso_prob_bin_{arch}_CausalCompact_BiDir" if task_key == "bin" else ""
    else:
        loso_col = f"loso_prob_bin_{arch}_{feat_cfg}" if task_key == "bin" else ""
    return ckpt_tag, feat_cfg, ckpt_path, loso_col


def _get_validated_regimes(arch: str) -> List[str]:
    """Exposes only model variants whose checkpoint and validation metadata exist on disk."""
    out = []
    if arch in VISUAL_ARCH_META:
        for reg in MODEL_REGIMES[arch]:
            _, _, ckpt_path, loso_csv = _parse_regime_to_ckpt(arch, reg, "3cls")
            if ckpt_path.exists() and Path(loso_csv).exists():
                out.append(reg)
        return out
    for reg in MODEL_REGIMES.get(arch, []):
        _, _, c_bin, _ = _parse_regime_to_ckpt(arch, reg, "bin")
        _, _, c_3c, _ = _parse_regime_to_ckpt(arch, reg, "3cls")
        if c_bin.exists() or c_3c.exists():
            out.append(reg)
    return out


def _get_available_architectures() -> List[str]:
    ordered = ["GRU", "LSTM", "XGBoost", "CNN", "ViT", "ViT + GRU", "ViT + LSTM", "CNN + GRU", "CNN + LSTM"]
    return [a for a in ordered if _get_validated_regimes(a)]


def _extract_session_features(
    session_name: str,
    groups: List[Dict],
    cached_data: Dict,
    vit_dict: Dict[str, np.ndarray],
    q_frames_map: Dict[str, Dict],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Builds exact 46 causal + 26 offline features dynamically for any session & partition."""
    fc_frames = sorted(cached_data.get("frames", []), key=lambda x: int(x.get("candidate_seq_idx", 0)))
    fc_fn_order = [f["filename"] for f in fc_frames]
    fn_to_sess_idx = {fn: i for i, fn in enumerate(fc_fn_order)}
    trans_map = {(t["frame_a"], t["frame_b"]): t for t in cached_data.get("transitions", [])}

    sess_lap_logs = {}
    sess_lap_causal_mean = {}
    sess_lap_causal_q = {}
    seen_laps = []
    tok_sets = {}
    cell_sets = {}

    for f in fc_frames:
        fn = f["filename"]
        lap = _safe_float(q_frames_map.get(fn, {}).get("laplacian_variance"), 0.0)
        llap = float(np.log1p(max(0.0, lap)))
        seen_laps.append(llap)
        sess_lap_logs[fn] = llap
        sess_lap_causal_mean[fn] = llap - float(np.mean(seen_laps))
        rank = sum(1 for x in seen_laps if x <= llap)
        sess_lap_causal_q[fn] = float(rank / len(seen_laps)) if len(seen_laps) > 1 else 0.5
        tok_sets[fn] = set(str(t).lower() for t in f.get("tokens", []))
        cell_sets[fn] = get_spatial_cells_16x16(f.get("bboxes", []))

    rows = []
    vit_list = []

    for g in groups:
        gid = int(g["group_id"])
        g_frames = sorted(g.get("frames", []), key=lambda x: int(x.get("candidate_seq_idx", 0)))
        L = len(g_frames)
        if L == 0:
            continue
        g_start_sec = float(g_frames[0].get("timestamp_sec", 0.0))
        g_max_uniq = max(max(1, len(tok_sets.get(gf["filename"], set()))) for gf in g_frames)
        g_max_cells = max(max(1, len(cell_sets.get(gf["filename"], set()))) for gf in g_frames)
        last_fn = g_frames[-1]["filename"]
        last_toks = tok_sets.get(last_fn, set())
        last_vit = vit_dict.get(last_fn)
        first_vit = vit_dict.get(g_frames[0]["filename"])

        cum_toks = set()
        cum_cells = set()
        causal_max_uniq = 0
        trailing_d = []
        trailing_ol = []
        seen_vits = []

        for pos, gf in enumerate(g_frames):
            fn = gf["filename"]
            s_idx = fn_to_sess_idx.get(fn, 0)
            curr_toks = tok_sets.get(fn, set())
            curr_cells = cell_sets.get(fn, set())
            curr_vit = vit_dict.get(fn)
            if curr_vit is None:
                curr_vit = np.zeros(768, dtype=np.float32)

            confs = [float(c) for c in gf.get("confidences", [])]
            n_tok = int(gf.get("num_tokens", len(gf.get("tokens", []))))
            n_uniq = len(curr_toks)
            n_cells = len(curr_cells)
            causal_max_uniq = max(causal_max_uniq, n_uniq)

            if s_idx == 0:
                is_sess_start = 1.0
                prev_tr = {}
                prev_toks = set()
                prev_cells = set()
            else:
                is_sess_start = 0.0
                prev_fn = fc_fn_order[s_idx - 1]
                prev_tr = trans_map.get((prev_fn, fn), {})
                prev_toks = tok_sets.get(prev_fn, set())
                prev_cells = cell_sets.get(prev_fn, set())

            prev_dt = _safe_float(prev_tr.get("delta_time_sec"), 0.0)
            prev_d_ssim = _safe_float(prev_tr.get("d_ssim"), 0.0)
            prev_d_ocr = _safe_float(prev_tr.get("d_ocr_jaccard"), 0.0)
            prev_d_lay = _safe_float(prev_tr.get("d_layout_iou"), 0.0)
            prev_d_vit = _safe_float(prev_tr.get("d_vit_cosine"), 0.0)
            prev_ocr_valid = 1.0 if (not is_sess_start and bool(prev_tr.get("ocr_valid_raw", False)) and prev_tr.get("ocr_preservation") is not None) else 0.0
            prev_ocr_pres = _safe_float(prev_tr.get("ocr_preservation"), 0.0) if prev_ocr_valid else 0.0
            prev_ocr_loss = _safe_float(prev_tr.get("ocr_loss"), 0.0) if prev_ocr_valid else 0.0
            prev_lay_valid = 1.0 if (not is_sess_start and bool(prev_tr.get("layout_valid", False))) else 0.0
            prev_lay_pres = _safe_float(prev_tr.get("layout_preservation"), 0.0) if prev_lay_valid else 0.0
            prev_lay_loss = _safe_float(prev_tr.get("layout_loss"), 0.0) if prev_lay_valid else 0.0

            if is_sess_start:
                prev_t_add = float(n_uniq)
                prev_t_rem = 0.0
                prev_t_net = float(n_uniq)
                prev_c_add = float(n_cells)
                prev_c_rem = 0.0
            else:
                prev_t_add = float(len(curr_toks - prev_toks))
                prev_t_rem = float(len(prev_toks - curr_toks))
                prev_t_net = float(n_uniq - len(prev_toks))
                prev_c_add = float(len(curr_cells - prev_cells))
                prev_c_rem = float(len(prev_cells - curr_cells))

            ocr_jitter_flag = 1.0 if (not is_sess_start and prev_d_ssim < 0.01 and prev_ocr_loss >= 0.20 and prev_ocr_valid == 1.0) else 0.0
            cum_t_add = float(len(curr_toks - cum_toks))
            cum_c_add = float(len(curr_cells - cum_cells))
            elapsed = max(0.0, float(gf.get("timestamp_sec", 0.0)) - g_start_sec)

            vit_start_dist = 1.0 - _vit_cos_sim(curr_vit, first_vit)
            vit_min_prev = min(1.0 - _vit_cos_sim(curr_vit, sv) for sv in seen_vits) if seen_vits else 1.0

            mean_5_d = float(np.mean(trailing_d[-5:])) if trailing_d else 0.0
            std_5_d = float(np.std(trailing_d[-5:])) if trailing_d else 0.0
            mean_5_o = float(np.mean(trailing_ol[-5:])) if trailing_ol else 0.0
            std_5_o = float(np.std(trailing_ol[-5:])) if trailing_ol else 0.0
            z_d = (prev_d_ssim - mean_5_d) / std_5_d if std_5_d > 1e-6 else 0.0
            z_o = (prev_ocr_loss - mean_5_o) / std_5_o if std_5_o > 1e-6 else 0.0

            has_next_sess = 1.0 if s_idx < len(fc_fn_order) - 1 else 0.0
            has_next_grp = 1.0 if pos < L - 1 else 0.0
            if has_next_sess:
                next_fn = fc_fn_order[s_idx + 1]
                next_tr = trans_map.get((fn, next_fn), {})
                next_toks = tok_sets.get(next_fn, set())
                next_dt = _safe_float(next_tr.get("delta_time_sec"), 0.0)
                next_d_ssim = _safe_float(next_tr.get("d_ssim"), 0.0)
                next_d_ocr = _safe_float(next_tr.get("d_ocr_jaccard"), 0.0)
                next_d_lay = _safe_float(next_tr.get("d_layout_iou"), 0.0)
                next_d_vit = _safe_float(next_tr.get("d_vit_cosine"), 0.0)
                next_ocr_valid = 1.0 if (bool(next_tr.get("ocr_valid_raw", False)) and next_tr.get("ocr_preservation") is not None) else 0.0
                next_ocr_pres = _safe_float(next_tr.get("ocr_preservation"), 0.0) if next_ocr_valid else 0.0
                next_ocr_loss = _safe_float(next_tr.get("ocr_loss"), 0.0) if next_ocr_valid else 0.0
                next_t_add = float(len(next_toks - curr_toks))
                next_t_rem = float(len(curr_toks - next_toks))
            else:
                next_dt = next_d_ssim = next_d_ocr = next_d_lay = next_d_vit = 0.0
                next_ocr_valid = next_ocr_pres = next_ocr_loss = next_t_add = next_t_rem = 0.0

            if pos < L - 1:
                fwd_pres_list = []
                fwd_vit_dists = []
                for j in range(pos + 1, L):
                    fn_j = g_frames[j]["filename"]
                    t_j = tok_sets.get(fn_j, set())
                    fwd_pres_list.append(len(curr_toks & t_j) / n_uniq if n_uniq > 0 else (1.0 if len(t_j) == 0 else 0.0))
                    fwd_vit_dists.append(1.0 - _vit_cos_sim(curr_vit, vit_dict.get(fn_j)))
                max_fwd_pres = float(max(fwd_pres_list))
                mean_fwd_pres = float(np.mean(fwd_pres_list))
                vit_min_fwd = float(min(fwd_vit_dists))
            else:
                max_fwd_pres = 1.0
                mean_fwd_pres = 1.0
                vit_min_fwd = 0.0

            ocr_loss_to_last = float(len(curr_toks - last_toks) / n_uniq) if n_uniq > 0 else 0.0
            q_cached = _safe_float(q_frames_map.get(fn, {}).get("quality_score"), 0.5)
            toks_preview = " ".join(gf.get("tokens", []))[:110]

            rows.append({
                "uid": f"{session_name}/{fn}",
                "group_id": gid,
                "filename": fn,
                "candidate_seq_idx": int(gf.get("candidate_seq_idx", pos)),
                "timestamp_sec": float(gf.get("timestamp_sec", 0.0)),
                "timestamp_str": str(gf.get("timestamp_str", "")),
                "pos_in_group": pos,
                "group_len": L,
                "ocr_preview": toks_preview,
                # Causal features
                "num_tokens": float(n_tok),
                "unique_tokens": float(n_uniq),
                "token_dup_ratio": float(1.0 - n_uniq / max(n_tok, 1)) if n_tok > 0 else 0.0,
                "num_boxes": float(gf.get("num_boxes", len(gf.get("bboxes", [])))),
                "spatial_cells_count": float(n_cells),
                "spatial_coverage_frac": float(n_cells / 256.0),
                "mean_conf": float(np.mean(confs)) if confs else 0.0,
                "min_conf": float(np.min(confs)) if confs else 0.0,
                "std_conf": float(np.std(confs)) if confs else 0.0,
                "has_ocr": 1.0 if n_tok > 0 else 0.0,
                "log_laplacian_var": sess_lap_logs.get(fn, 0.0),
                "lap_vs_causal_mean": sess_lap_causal_mean.get(fn, 0.0),
                "lap_causal_quantile": sess_lap_causal_q.get(fn, 0.5),
                "is_session_start": is_sess_start,
                "prev_dt_sec": prev_dt,
                "log_prev_dt": float(np.log1p(max(0.0, prev_dt))),
                "prev_d_ssim": prev_d_ssim,
                "prev_d_ocr_jaccard": prev_d_ocr,
                "prev_d_layout_iou": prev_d_lay,
                "prev_d_vit_cosine": prev_d_vit,
                "prev_ocr_preservation": prev_ocr_pres,
                "prev_ocr_loss": prev_ocr_loss,
                "prev_ocr_valid": prev_ocr_valid,
                "prev_layout_preservation": prev_lay_pres,
                "prev_layout_loss": prev_lay_loss,
                "prev_layout_valid": prev_lay_valid,
                "prev_tokens_added": prev_t_add,
                "prev_tokens_removed": prev_t_rem,
                "prev_tokens_net": prev_t_net,
                "prev_cells_added": prev_c_add,
                "prev_cells_removed": prev_c_rem,
                "ocr_jitter_prev_flag": ocr_jitter_flag,
                "is_group_start": 1.0 if pos == 0 else 0.0,
                "causal_pos_idx": float(pos),
                "causal_elapsed_sec": elapsed,
                "log_causal_elapsed": float(np.log1p(elapsed)),
                "cum_tokens_added": cum_t_add,
                "cum_token_novelty_ratio": float(cum_t_add / n_uniq) if n_uniq > 0 else 0.0,
                "cum_cells_added": cum_c_add,
                "cum_cell_novelty_ratio": float(cum_c_add / n_cells) if n_cells > 0 else 0.0,
                "tokens_vs_causal_group_max": float(n_uniq / max(1, causal_max_uniq)),
                "vit_dist_from_group_start": vit_start_dist,
                "vit_min_dist_prev_in_group": vit_min_prev,
                "trailing_5_mean_d_ssim": mean_5_d,
                "z_prev_d_ssim": float(np.clip(z_d, -10.0, 10.0)),
                "z_prev_ocr_loss": float(np.clip(z_o, -10.0, 10.0)),
                # Offline features
                "has_next_in_session": has_next_sess,
                "has_next_in_group": has_next_grp,
                "next_dt_sec": next_dt,
                "log_next_dt": float(np.log1p(max(0.0, next_dt))),
                "dwell_ratio_next_vs_prev": float(np.log1p(max(0.0, next_dt)) - np.log1p(max(0.0, prev_dt))),
                "next_d_ssim": next_d_ssim,
                "next_d_ocr_jaccard": next_d_ocr,
                "next_d_layout_iou": next_d_lay,
                "next_d_vit_cosine": next_d_vit,
                "next_ocr_preservation": next_ocr_pres,
                "next_ocr_loss": next_ocr_loss,
                "next_ocr_valid": next_ocr_valid,
                "next_tokens_added": next_t_add,
                "next_tokens_removed": next_t_rem,
                "is_last_in_group": 1.0 if pos == L - 1 else 0.0,
                "rel_pos_in_group": float(pos / max(L - 1, 1)),
                "frames_remaining_in_group": float(L - 1 - pos),
                "group_len_offline": float(L),
                "tokens_vs_group_max_offline": float(n_uniq / g_max_uniq),
                "cells_vs_group_max_offline": float(n_cells / g_max_cells),
                "max_fwd_ocr_pres_in_group": max_fwd_pres,
                "mean_fwd_ocr_pres_in_group": mean_fwd_pres,
                "ocr_loss_to_group_last": ocr_loss_to_last,
                "vit_sim_to_last_in_group": _vit_cos_sim(curr_vit, last_vit),
                "vit_min_dist_fwd_in_group": vit_min_fwd,
                "quality_score_cached": q_cached,
            })
            vit_list.append(curr_vit.astype(np.float32))
            cum_toks.update(curr_toks)
            cum_cells.update(curr_cells)
            seen_vits.append(curr_vit)
            trailing_d.append(prev_d_ssim)
            trailing_ol.append(prev_ocr_loss)

    df = pd.DataFrame(rows)
    vit_mat = np.vstack(vit_list) if vit_list else np.zeros((0, 768), dtype=np.float32)
    return df, vit_mat


def _run_checkpoint_inference(
    df_feat: pd.DataFrame,
    vit_mat: np.ndarray,
    preprocs: Dict,
    arch: str,
    feat_cfg: str,
    ckpt_path: Path,
    task_key: str,
) -> pd.DataFrame:
    """Runs saved checkpoint forward pass and returns per-frame probabilities."""
    p_info = preprocs[feat_cfg]
    X_tab = p_info["scaler"].transform(df_feat[p_info["feat_cols"]].values.astype(np.float32)).astype(np.float32)
    if p_info["use_vit_pca"]:
        V_sc = p_info["pca_scaler"].transform(p_info["pca"].transform(vit_mat)).astype(np.float32)
        X = np.hstack([X_tab, V_sc]).astype(np.float32)
    else:
        X = X_tab

    n_rows = len(df_feat)
    prob_kf = np.zeros(n_rows, dtype=np.float32)
    prob_state = np.zeros(n_rows, dtype=np.float32)
    prob_final = np.zeros(n_rows, dtype=np.float32)

    if arch == "XGBoost":
        clf = xgb.XGBClassifier()
        clf.load_model(str(ckpt_path))
        probs = clf.predict_proba(X)
        if task_key == "bin":
            prob_kf = probs[:, 1]
        else:
            prob_state = probs[:, 1]
            prob_final = probs[:, 2]
            prob_kf = prob_state + prob_final
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = SeqKeyframeRNN(
            in_dim=ckpt["in_dim"],
            hidden_dim=ckpt["hidden_dim"],
            out_dim=ckpt["out_dim"],
            rnn_type=ckpt["rnn_type"],
            bidirectional=ckpt["bidirectional"],
            dropout=0.0,
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        # Group sequences in order
        groups_meta = []
        for gid, gdf in df_feat.groupby("group_id", sort=False):
            gdf = gdf.sort_values("pos_in_group")
            idxs = gdf.index.values
            groups_meta.append((idxs, X[idxs]))
        max_len = max(len(x) for _, x in groups_meta)
        B = len(groups_meta)
        D = X.shape[1]
        x_pad = np.zeros((B, max_len, D), dtype=np.float32)
        lengths = np.zeros(B, dtype=np.int64)
        for b, (idxs, gx) in enumerate(groups_meta):
            L = len(idxs)
            lengths[b] = L
            x_pad[b, :L] = gx

        with torch.no_grad():
            x_t = torch.tensor(x_pad, device=device)
            l_t = torch.tensor(lengths, dtype=torch.int64)
            logits = model(x_t, l_t)
            if task_key == "bin":
                pr = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                for b, (idxs, _) in enumerate(groups_meta):
                    prob_kf[idxs] = pr[b, : len(idxs)]
            else:
                pr = torch.softmax(logits, dim=-1).cpu().numpy()
                for b, (idxs, _) in enumerate(groups_meta):
                    L = len(idxs)
                    prob_state[idxs] = pr[b, :L, 1]
                    prob_final[idxs] = pr[b, :L, 2]
                    prob_kf[idxs] = prob_state[idxs] + prob_final[idxs]

    out = df_feat[["uid", "group_id", "filename", "pos_in_group", "group_len", "timestamp_sec", "timestamp_str", "ocr_preview", "prev_d_ssim", "next_dt_sec", "num_tokens"]].copy()
    out["prob_kf"] = prob_kf
    out["prob_state"] = prob_state
    out["prob_final"] = prob_final
    return out


class _UICNNEncoder(nn.Module):
    """Pretrained ResNet-18 encoder matching training checkpoint parameter hierarchy."""

    def __init__(self):
        super().__init__()
        rn = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        rn.fc = nn.Identity()
        self.backbone = rn
        self.out_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class _UIViTEncoder(nn.Module):
    """Pretrained ViT-B/16 CLS encoder matching training checkpoint parameter hierarchy."""

    def __init__(self):
        super().__init__()
        self.backbone = ViTModel.from_pretrained(
            "google/vit-base-patch16-224",
            add_pooling_layer=False,
            local_files_only=True,
        )
        self.out_dim = 768

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values=x).last_hidden_state[:, 0]


class _UIFrameVisualClassifier(nn.Module):
    """Standalone CNN or ViT 3-class individual-frame classifier."""

    def __init__(self, backbone_type: str, dropout: float = 0.0):
        super().__init__()
        self.encoder = _UICNNEncoder() if backbone_type == "cnn" else _UIViTEncoder()
        d = self.encoder.out_dim
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(dropout),
            nn.Linear(d, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(128, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


class _UIHybridVisualRNN(nn.Module):
    """Hybrid CNN/ViT + BiGRU/BiLSTM chronological sequence classifier."""

    def __init__(self, backbone_type: str, rnn_type: str, hidden_dim: int = 32, dropout: float = 0.0):
        super().__init__()
        self.encoder = _UICNNEncoder() if backbone_type == "cnn" else _UIViTEncoder()
        d_in = self.encoder.out_dim
        self.proj = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Dropout(dropout),
            nn.Linear(d_in, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
        )
        rnn_cls = nn.GRU if rnn_type.upper() == "GRU" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=64,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim * 2, 3),
        )

    def forward_sequence(self, feat_seq: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        t_max = feat_seq.size(1)
        h = self.proj(feat_seq)
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out_packed, batch_first=True, total_length=t_max)
        return self.head(out)


@st.cache_data(max_entries=3, show_spinner="Loading & resizing session candidate images (224x224)...")
def _cached_session_images_u8(session_name: str, cand_img_dir: str, filenames: Tuple[str, ...]) -> np.ndarray:
    """Loads RGB images resized cleanly to uint8 [N, 3, 224, 224] once per session."""
    arrs = []
    for fn in filenames:
        p = os.path.join(cand_img_dir, fn)
        with Image.open(p) as im:
            rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            arrs.append(np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1).copy())
    return np.stack(arrs, axis=0) if arrs else np.zeros((0, 3, 224, 224), dtype=np.uint8)


@st.cache_resource(max_entries=2, show_spinner="Loading pretrained visual backbone & UI checkpoint...")
def _load_visual_ui_model(ckpt_path_str: str) -> Tuple[nn.Module, Dict]:
    """Reconstructs visual/hybrid model from pretrained local cache + saved trainable_state_dict."""
    torch.set_num_threads(2)
    ckpt = torch.load(ckpt_path_str, map_location="cpu", weights_only=True)
    arch_type = str(ckpt["arch_type"])
    temporal_type = str(ckpt.get("temporal_type", "none"))
    hidden_dim = int(ckpt.get("hidden_dim", 32))
    if temporal_type == "none":
        model = _UIFrameVisualClassifier(backbone_type=arch_type, dropout=0.0)
    else:
        model = _UIHybridVisualRNN(backbone_type=arch_type, rnn_type=temporal_type, hidden_dim=hidden_dim, dropout=0.0)

    trainable_sd = ckpt["trainable_state_dict"]
    incompatible = model.load_state_dict(trainable_sd, strict=False)
    missing_trainable = set(trainable_sd.keys()) & set(incompatible.missing_keys)
    if missing_trainable or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch for {ckpt_path_str}: missing_trainable={sorted(missing_trainable)}, unexpected={sorted(incompatible.unexpected_keys)}"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    meta = {k: ckpt[k] for k in ckpt if k != "trainable_state_dict"}
    return model, meta


def _run_visual_checkpoint_inference(
    df_feat: pd.DataFrame,
    session_name: str,
    cand_img_dir: str,
    ckpt_path: Path,
) -> pd.DataFrame:
    """Runs individual-image (CNN/ViT) or group-sequence (Hybrid RNN) inference from actual frame images."""
    model, meta = _load_visual_ui_model(str(ckpt_path))
    device = next(model.parameters()).device
    filenames = tuple(df_feat["filename"].astype(str).tolist())
    imgs_u8 = _cached_session_images_u8(session_name, cand_img_dir, filenames)

    mean_t = torch.tensor(meta["mean"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(meta["std"], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    n_rows = len(df_feat)
    prob_state = np.zeros(n_rows, dtype=np.float32)
    prob_final = np.zeros(n_rows, dtype=np.float32)
    prob_kf = np.zeros(n_rows, dtype=np.float32)

    temporal_type = str(meta.get("temporal_type", "none"))
    batch_sz = 32
    with torch.no_grad():
        if temporal_type == "none":
            all_probs = []
            for i in range(0, n_rows, batch_sz):
                chunk_np = np.array(imgs_u8[i : i + batch_sz], copy=True)
                xb = torch.from_numpy(chunk_np).to(device).float().div_(255.0)
                xb = (xb - mean_t) / std_t
                logits = model(xb)
                all_probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
            pr = np.vstack(all_probs) if all_probs else np.zeros((0, 3), dtype=np.float32)
            prob_state = pr[:, 1]
            prob_final = pr[:, 2]
            prob_kf = prob_state + prob_final
        else:
            # Encode all candidate frame images in chunks, then feed exact chronological L2.1 group sequences to BiRNN
            emb_chunks = []
            for i in range(0, n_rows, batch_sz):
                chunk_np = np.array(imgs_u8[i : i + batch_sz], copy=True)
                xb = torch.from_numpy(chunk_np).to(device).float().div_(255.0)
                xb = (xb - mean_t) / std_t
                emb_chunks.append(model.encoder(xb).float())
            all_embs = torch.cat(emb_chunks, dim=0)

            for _, gdf in df_feat.groupby("group_id", sort=False):
                gdf_ord = gdf.sort_values("pos_in_group")
                idxs = np.array(gdf_ord.index.values, dtype=np.int64, copy=True)
                idx_t = torch.from_numpy(idxs).to(device)
                seq = all_embs[idx_t].unsqueeze(0)
                lengths = torch.tensor([len(idxs)], dtype=torch.int64)
                logits = model.forward_sequence(seq, lengths)
                pr = torch.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
                prob_state[idxs] = pr[:, 1]
                prob_final[idxs] = pr[:, 2]
                prob_kf[idxs] = prob_state[idxs] + prob_final[idxs]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = df_feat[["uid", "group_id", "filename", "pos_in_group", "group_len", "timestamp_sec", "timestamp_str", "ocr_preview", "prev_d_ssim", "next_dt_sec", "num_tokens"]].copy()
    out["prob_kf"] = prob_kf
    out["prob_state"] = prob_state
    out["prob_final"] = prob_final
    return out


def _apply_decision_rule(
    pred_df: pd.DataFrame,
    task_key: str,
    decision_mode: str,
    thresh: float,
    budget_k: int,
    scope_indices: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Converts continuous probabilities into binary selection & role predictions."""
    n = len(pred_df)
    sel_mask = np.zeros(n, dtype=bool)
    pred_role = np.array(["none"] * n, dtype=object)

    if decision_mode.startswith("Top-K"):
        pool_idx = scope_indices if scope_indices is not None else np.arange(n)
        k_eff = min(max(1, budget_k), len(pool_idx))
        scores = pred_df["prob_kf"].values[pool_idx]
        top_local = np.argsort(scores, kind="mergesort")[::-1][:k_eff]
        chosen_idx = pool_idx[top_local]
        sel_mask[chosen_idx] = True
        if task_key == "3cls":
            for i in chosen_idx:
                pred_role[i] = "final" if pred_df["prob_final"].iloc[i] >= pred_df["prob_state"].iloc[i] else "state"
        else:
            pred_role[chosen_idx] = "keyframe"
    elif task_key == "3cls" and "Argmax" in decision_mode:
        p_bg = 1.0 - pred_df["prob_kf"].values
        probs_3 = np.stack([p_bg, pred_df["prob_state"].values, pred_df["prob_final"].values], axis=1)
        cls_id = np.argmax(probs_3, axis=1)
        sel_mask = cls_id > 0
        pred_role[cls_id == 1] = "state"
        pred_role[cls_id == 2] = "final"
    else:
        sel_mask = pred_df["prob_kf"].values >= thresh
        if task_key == "3cls":
            for i in np.where(sel_mask)[0]:
                pred_role[i] = "final" if pred_df["prob_final"].iloc[i] >= pred_df["prob_state"].iloc[i] else "state"
        else:
            pred_role[sel_mask] = "keyframe"

    return sel_mask, pred_role


def _compute_gt_metrics(eval_df: pd.DataFrame, sel_col: str = "is_selected") -> Dict:
    y = (eval_df["gt_role"].isin(["state", "final"])).astype(int).values
    p = eval_df[sel_col].astype(int).values
    roles = eval_df["gt_role"].values
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fin_tot = int((roles == "final").sum())
    st_tot = int((roles == "state").sum())
    fin_tp = int(((p == 1) & (roles == "final")).sum())
    st_tp = int(((p == 1) & (roles == "state")).sum())
    return {
        "GT_Total": int(y.sum()),
        "Pred_K": int(p.sum()),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "Final_Rec": fin_tp / fin_tot if fin_tot else None,
        "State_Rec": st_tp / st_tot if st_tot else None,
    }


def _render_supervised_group_gallery(
    grp_df: pd.DataFrame,
    cand_img_dir: str,
    has_gt: bool,
    show_e1_overlay: bool,
    cols_per_row: int,
    inspect_key: str,
    tab_prefix: str = "main",
):
    sort_cols = [c for c in ["timestamp_sec", "candidate_seq_idx", "group_id", "pos_in_group"] if c in grp_df.columns]
    if sort_cols:
        grp_df = grp_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    else:
        grp_df = grp_df.reset_index(drop=True)
    n_frames = len(grp_df)
    for row_start in range(0, n_frames, cols_per_row):
        chunk = grp_df.iloc[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for c_idx, (_, fr) in enumerate(chunk.iterrows()):
            with cols[c_idx]:
                fn = fr["filename"]
                fr_path = os.path.join(cand_img_dir, fn)
                b64 = _get_image_b64_src(fr_path)
                is_sel = bool(fr["is_selected"])
                gt_role = fr["gt_role"]
                is_gt = gt_role in ("state", "final")
                prob_kf = float(fr["prob_kf"])
                pred_r = fr["pred_role"]
                is_e1 = bool(fr.get("is_e1", False))

                if has_gt:
                    if is_sel and is_gt:
                        border_style = "2px solid #10b981"
                        bg_color = "rgba(16, 185, 129, 0.08)"
                        status_badge = f"<span style='background:#059669; color:#fff; font-size:0.65rem; font-weight:700; padding:2px 6px; border-radius:4px;'>✓ TP ({gt_role.upper()})</span>"
                    elif is_sel and not is_gt:
                        border_style = "2px solid #f59e0b"
                        bg_color = "rgba(245, 158, 11, 0.08)"
                        status_badge = "<span style='background:#d97706; color:#fff; font-size:0.65rem; font-weight:700; padding:2px 6px; border-radius:4px;'>✗ FP</span>"
                    elif not is_sel and is_gt:
                        border_style = "2px dashed #ef4444"
                        bg_color = "rgba(239, 68, 68, 0.08)"
                        status_badge = f"<span style='background:#dc2626; color:#fff; font-size:0.65rem; font-weight:700; padding:2px 6px; border-radius:4px;'>! MISSED {gt_role.upper()}</span>"
                    else:
                        border_style = "1px solid #27272a"
                        bg_color = "transparent"
                        status_badge = "<span style='color:#71717a; font-size:0.65rem;'>TN (Pruned)</span>"
                else:
                    if is_sel:
                        border_style = "2px solid #10b981"
                        bg_color = "rgba(16, 185, 129, 0.08)"
                        r_lbl = pred_r.upper() if pred_r != "keyframe" else "KEYFRAME"
                        status_badge = f"<span style='background:#059669; color:#fff; font-size:0.65rem; font-weight:700; padding:2px 6px; border-radius:4px;'>{r_lbl}</span>"
                    else:
                        border_style = "1px solid #27272a"
                        bg_color = "transparent"
                        status_badge = "<span style='color:#71717a; font-size:0.65rem;'>Pruned</span>"

                prob_pill = f"<span style='background:#27272a; color:#e4e4e7; font-size:0.65rem; padding:2px 6px; border-radius:4px;'>p={prob_kf:.2f}</span>"
                e1_pill = ""
                if show_e1_overlay and is_e1:
                    e1_pill = "<span style='background:#1d4ed8; color:#fff; font-size:0.60rem; padding:1px 5px; border-radius:3px; margin-left:4px;'>E1</span>"

                if b64:
                    st.markdown(
                        f"<div style='border: {border_style}; border-radius: 8px; padding: 6px; background-color: {bg_color}; margin-bottom: 6px;'>"
                        f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;'>"
                        f"<span>{status_badge}{e1_pill}</span>{prob_pill}"
                        f"</div>"
                        f"<img src='{b64}' style='width: 100%; border-radius: 6px; display: block;' loading='lazy'>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"**{fr['timestamp_str']}** `G{int(fr['group_id'])} · pos {int(fr['pos_in_group'])+1}/{int(fr['group_len'])}` | `{fn}`")
                    if fr["ocr_preview"]:
                        st.caption(f"`{fr['ocr_preview'][:48]}`")
                    if st.button("Open", key=f"btn_sup_{tab_prefix}_{int(fr['group_id'])}_{fn}_{row_start}_{c_idx}", use_container_width=True):
                        st.session_state[inspect_key] = fn
                        st.rerun()


@st.cache_data(show_spinner="Extracting causal & offline features + Frozen E1 baseline...")
def _cached_session_bundle(session_name: str, part_label: str) -> Optional[Tuple[pd.DataFrame, np.ndarray, set, List[Dict]]]:
    session_path = os.path.join("sessions", session_name)
    runs_file = os.path.join(session_path, "level2", "grouping_runs.json")
    cached_data, cached_vit = load_cached_features(session_path)
    if cached_data is None or not os.path.exists(runs_file):
        return None
    with open(runs_file, "r", encoding="utf-8") as f:
        run_data = json.load(f)
    if part_label.startswith("A2"):
        groups = run_data.get("approach_a2", {}).get("groups", [])
    elif part_label.startswith("B2"):
        groups = run_data.get("approach_b2", {}).get("groups", [])
    else:
        groups = run_data.get("approach_a1", {}).get("groups", [])
    if not groups:
        return None
    all_fns = [f["filename"] for f in cached_data.get("frames", [])]
    q_cache_data = load_or_compute_quality_cache(session_path, all_fns, q_min=0.20)
    q_frames_map = q_cache_data.get("frames", {})
    quality_lookup = {fn: rec.get("quality_score", 0.5) for fn, rec in q_frames_map.items()}
    trans_lookup = {(t["frame_a"], t["frame_b"]): t for t in cached_data.get("transitions", [])}
    vit_dict = cached_vit or {}
    df_feat, vit_mat = _extract_session_features(session_name, groups, cached_data, vit_dict, q_frames_map)
    e1_results = KeyframeSelectorL2_2.run_all_groups(
        groups=groups,
        mode="E1",
        vit_embeddings=vit_dict,
        cached_transitions_map=trans_lookup,
        quality_map=quality_lookup,
    )
    e1_selected_set = {fn for r in e1_results for fn in r.get("selected_filenames", [])}
    return df_feat, vit_mat, e1_selected_set, groups


def render_l2_supervised_pilot_lab():
    col_t_title, col_t_j1, col_t_j2 = st.columns([2.2, 1.0, 1.0])
    with col_t_title:
        st.markdown("### Level 2.2 (Experimental Pilot) — Supervised Model Testing Lab")
    with col_t_j1:
        def _jump_l22():
            st.session_state["_redirect_module"] = "Level 2.2 Keyframe Lab"
            st.session_state["selected_module"] = "Level 2.2 Keyframe Lab"
            st.session_state["_sidebar_module_widget"] = "Level 2.2 Keyframe Lab"
        st.button("📦 Frozen L2.2 Lab", use_container_width=True, on_click=_jump_l22)
    with col_t_j2:
        def _jump_curator():
            st.session_state["_redirect_module"] = "Manual Keyframe Selector"
            st.session_state["selected_module"] = "Manual Keyframe Selector"
            st.session_state["_sidebar_module_widget"] = "Manual Keyframe Selector"
        st.button("🎯 Manual Curator", use_container_width=True, on_click=_jump_curator)

    st.info(
        "**Isolated Experimental Harness:** Evaluates all nine validated supervised architectures "
        "(`GRU`, `LSTM`, `XGBoost`, `CNN`, `ViT`, `ViT + GRU`, `ViT + LSTM`, `CNN + GRU`, `CNN + LSTM`) "
        "side-by-side against Frozen L2.2 (`Mode E1`) and human ground truth. L1, L2.1, and production L2.2 remain unmodified."
    )

    preprocs = _load_preprocessors()
    feat_meta = _load_feature_meta()
    loso_ref_df = _load_loso_reference_df()
    if preprocs is None or feat_meta is None:
        st.error("Supervised pilot artifacts (`preprocessors.joblib` / `feature_meta.json`) not found under `scratch/l2_supervised_pilot/`.")
        return

    # -------------------------------------------------------------
    # 1. SESSION & PARTITION SELECTION
    # -------------------------------------------------------------
    st.markdown("#### 1. Select Input Session & Level 2.1 Partition")
    sessions_root = "sessions"
    all_raw_sessions = sorted([d for d in os.listdir(sessions_root) if os.path.isdir(os.path.join(sessions_root, d))])
    valid_l2_sessions = [d for d in all_raw_sessions if os.path.exists(os.path.join(sessions_root, d, "level2", "grouping_runs.json"))]
    if not valid_l2_sessions:
        st.warning("No sessions with completed Level 2 grouping (`grouping_runs.json`) found.")
        return

    # Show unseen streamlit-session first so user notices truly unseen testing option, followed by GT sessions
    prioritized = [s for s in valid_l2_sessions if s not in TRAINED_GT_SESSIONS] + [s for s in valid_l2_sessions if s in TRAINED_GT_SESSIONS]

    col_s1, col_s2, col_s3 = st.columns([1.5, 1.5, 1.1])
    with col_s1:
        chosen_session = st.selectbox("Select Video Session", prioritized, index=0, key="sup_pilot_session_pick")

    session_path = os.path.join(sessions_root, chosen_session)
    l2_dir = os.path.join(session_path, "level2")
    cached_data, cached_vit = load_cached_features(session_path)
    runs_file = os.path.join(l2_dir, "grouping_runs.json")

    if cached_data is None or not os.path.exists(runs_file):
        st.warning(f"Session `{chosen_session}` is missing cached features or `grouping_runs.json`.")
        return

    with open(runs_file, "r", encoding="utf-8") as f:
        run_data = json.load(f)

    available_partitions = {}
    if "approach_a2" in run_data and "groups" in run_data["approach_a2"]:
        available_partitions["A2: Improved Asymmetric (Default)"] = run_data["approach_a2"]["groups"]
    if "approach_b2" in run_data and "groups" in run_data["approach_b2"]:
        available_partitions["B2: Multimodal (A2 + ViT)"] = run_data["approach_b2"]["groups"]
    if "approach_a1" in run_data and "groups" in run_data["approach_a1"]:
        available_partitions["A1: Frozen Baseline"] = run_data["approach_a1"]["groups"]

    with col_s2:
        chosen_part_label = st.selectbox(
            "Level 2.1 Group Partition",
            list(available_partitions.keys()),
            index=0,
            key=f"sup_pilot_part_{chosen_session}",
        )
        active_groups = available_partitions[chosen_part_label]

    try:
        cand_img_dir = resolve_candidate_image_dir(session_path)
    except FileNotFoundError:
        st.error(f"Candidate image directory missing in `{session_path}`.")
        return

    gt_path = os.path.join(l2_dir, "l2_2_ground_truth.csv")
    has_gt = os.path.exists(gt_path)
    gt_role_map = {}
    if has_gt:
        gt_df = pd.read_csv(gt_path)
        role_col = "role_type" if "role_type" in gt_df.columns else "role"
        gt_role_map = {str(r["frame_filename"]): str(r[role_col]) for _, r in gt_df.iterrows()}

    with col_s3:
        st.metric("Candidate Frames", len(cached_data.get("frames", [])), delta=f"{len(active_groups)} groups")
        if chosen_session in TRAINED_GT_SESSIONS:
            st.caption(f"⚠️ **Pilot Train Session** ({len(gt_role_map)} GT keyframes)")
        elif has_gt:
            st.caption(f"✅ **Unseen + Annotated** ({len(gt_role_map)} GT)")
        else:
            st.caption("✅ **Unseen Session** (No GT CSV — Visual Eval)")

    # Cached heavy extraction + Frozen E1 baseline
    bundle = _cached_session_bundle(chosen_session, chosen_part_label)
    if bundle is None:
        st.warning("Could not build features for the selected session/partition.")
        return
    df_feat, vit_mat, e1_selected_set, active_groups = bundle
    if df_feat.empty:
        st.warning("No frames found inside selected partition groups.")
        return

    st.markdown("---")

    # -------------------------------------------------------------
    # 2. MODEL & EVALUATION WORKFLOW CONFIGURATION
    # -------------------------------------------------------------
    st.markdown("#### 2. Configure Trained Supervised Model & Decision Rule")

    workflow_mode = st.radio(
        "Inspection Mode",
        ["Single Model Inspection", "Compare Trained Models + Frozen E1 Side-by-Side"],
        horizontal=True,
        key="sup_pilot_workflow_mode",
    )

    # Scope & visual controls
    scope_opts = ["Batch All Groups"] + [
        f"Group {g['group_id']} ({g['frame_count']} frames | {g['start_timestamp']} -> {g['end_timestamp']})"
        for g in active_groups
    ]

    avail_archs = _get_available_architectures()
    if not avail_archs:
        st.error("No validated pilot checkpoints found under `scratch/l2_supervised_pilot/`.")
        return

    if workflow_mode == "Single Model Inspection":
        c_m1, c_m2, c_m3 = st.columns([1.0, 1.7, 1.0])
        with c_m1:
            arch = st.selectbox("Model Architecture", avail_archs, index=0, key="sup_pilot_arch")
        is_visual_arch = arch in VISUAL_ARCH_META
        valid_regimes = _get_validated_regimes(arch)
        with c_m2:
            regime_lbl_title = "Backbone Mode & Checkpoint Variant" if is_visual_arch else "Temporality & Feature Set"
            regime_label = st.selectbox(regime_lbl_title, valid_regimes, index=0, key=f"sup_pilot_regime_{arch}")
        with c_m3:
            if is_visual_arch:
                task_label = st.selectbox(
                    "Trained Task Target",
                    ["3-Class (Bg / State / Final)"],
                    index=0,
                    key=f"sup_pilot_task_{arch}",
                )
            else:
                task_label = st.selectbox(
                    "Trained Task Target",
                    ["3-Class (Bg / State / Final)", "Binary (Keyframe vs Bg)"],
                    index=0,
                    key="sup_pilot_task",
                )
            task_key = "3cls" if "3-Class" in task_label else "bin"

        if is_visual_arch:
            _, input_spec = VISUAL_ARCH_META[arch]
            st.caption(f"Input Representation: **{input_spec}** | Pretrained cache loaded without retraining.")
        else:
            st.caption(
                f"Input Representation: **{'Tabular Engineered Features' if arch == 'XGBoost' else 'Chronological Feature Sequences'}**."
            )

        ckpt_tag, feat_cfg, ckpt_path, loso_ref_or_col = _parse_regime_to_ckpt(arch, regime_label, task_key)
        if is_visual_arch:
            can_use_loso = (
                chosen_session in TRAINED_GT_SESSIONS
                and "A2" in chosen_part_label
                and Path(loso_ref_or_col).exists()
            )
        else:
            can_use_loso = (
                chosen_session in TRAINED_GT_SESSIONS
                and "A2" in chosen_part_label
                and loso_ref_df is not None
                and bool(loso_ref_or_col)
                and loso_ref_or_col in loso_ref_df.columns
            )

        c_d1, c_d2, c_d3 = st.columns([1.3, 1.4, 1.1])
        with c_d1:
            source_opts = ["Live Checkpoint Inference (Trained Weights)"]
            if can_use_loso:
                source_opts.append("Honest Held-Out LOSO (Out-of-Fold Precomputed)")
            eval_source = st.selectbox(
                "Prediction Source",
                source_opts,
                index=0,
                key=f"sup_pilot_src_{chosen_session}_{task_key}_{arch}",
            )
            if "Live" in eval_source and chosen_session in TRAINED_GT_SESSIONS:
                if is_visual_arch:
                    loso_hint = "Switch Prediction Source to `Held-Out LOSO` (3-Class OOF on A2)" if "A2" in chosen_part_label else "Switch to A2 partition for `Held-Out LOSO`"
                else:
                    loso_hint = "Switch Prediction Source to `Held-Out LOSO` (Binary on A2)" if task_key == "bin" else "Switch Task to `Binary` for precomputed `Held-Out LOSO`"
                st.caption(f"Note: `Live Checkpoint` weights saw this session during 7-session pilot training. {loso_hint} or test `streamlit-session` for unseen evaluation.")

        with c_d2:
            dec_opts = ["Model Threshold (p >= tau)", "Top-K Budget (Rank by P(keyframe))"]
            if task_key == "3cls" and ("Live" in eval_source or is_visual_arch):
                dec_opts.insert(0, "3-Class Argmax (Default Classifier)")
            decision_mode = st.selectbox("Score -> Selection Rule", dec_opts, index=0, key=f"sup_pilot_dec_{task_key}_{eval_source}_{is_visual_arch}")

            thresh = 0.50
            budget_k = max(1, len(e1_selected_set))
            if "Threshold" in decision_mode:
                thresh = st.slider("Probability Threshold (tau)", 0.05, 0.95, 0.50, 0.05, key="sup_pilot_thresh")
            elif "Top-K" in decision_mode:
                max_k_scope = len(df_feat)
                default_k = min(max_k_scope, len(e1_selected_set) if len(e1_selected_set) > 0 else max(1, int(round(0.10 * max_k_scope))))
                budget_k = st.slider(
                    f"Target Budget K (E1={len(e1_selected_set)}, ~10%={max(1, int(round(0.10*max_k_scope)))})",
                    1,
                    max_k_scope,
                    default_k,
                    1,
                    key=f"sup_pilot_budget_{chosen_session}",
                )

        with c_d3:
            selected_scope = st.selectbox("Processing Scope", scope_opts, index=0, key=f"sup_pilot_scope_{chosen_session}")
            show_e1_overlay = st.checkbox("Overlay Frozen E1 Badges", value=True, key="sup_pilot_e1_overlay")

        # Run selected prediction source
        try:
            if "Held-Out LOSO" in eval_source:
                if is_visual_arch:
                    vis_loso_all = pd.read_csv(loso_ref_or_col)
                    sess_loso = vis_loso_all[vis_loso_all["session"] == chosen_session].set_index("filename")
                    pred_df = df_feat[["uid", "group_id", "filename", "pos_in_group", "group_len", "timestamp_sec", "timestamp_str", "ocr_preview", "prev_d_ssim", "next_dt_sec", "num_tokens"]].copy()
                    pred_df["prob_kf"] = [float(sess_loso.loc[fn, "prob_kf"]) for fn in pred_df["filename"]]
                    pred_df["prob_state"] = [float(sess_loso.loc[fn, "prob_state"]) for fn in pred_df["filename"]]
                    pred_df["prob_final"] = [float(sess_loso.loc[fn, "prob_final"]) for fn in pred_df["filename"]]
                    eff_task_key = "3cls"
                else:
                    sess_loso = loso_ref_df[loso_ref_df["session"] == chosen_session].set_index("filename")
                    pred_df = df_feat[["uid", "group_id", "filename", "pos_in_group", "group_len", "timestamp_sec", "timestamp_str", "ocr_preview", "prev_d_ssim", "next_dt_sec", "num_tokens"]].copy()
                    pred_df["prob_kf"] = [float(sess_loso.loc[fn, loso_ref_or_col]) for fn in pred_df["filename"]]
                    pred_df["prob_state"] = 0.0
                    pred_df["prob_final"] = 0.0
                    eff_task_key = "bin"
            else:
                if not ckpt_path.exists():
                    st.error(f"Checkpoint not found: `{ckpt_path}`")
                    return
                t_start = time.time()
                if is_visual_arch:
                    pred_df = _run_visual_checkpoint_inference(df_feat, chosen_session, cand_img_dir, ckpt_path)
                else:
                    pred_df = _run_checkpoint_inference(df_feat, vit_mat, preprocs, arch, feat_cfg, ckpt_path, task_key)
                st.caption(f"Live inference `{ckpt_tag}_{task_key}` completed in `{(time.time()-t_start)*1000:.1f} ms`.")
                eff_task_key = task_key
        except Exception as e:
            traceback.print_exc()
            st.error(f"Inference failed: {e}")
            return

        pred_df["gt_role"] = [gt_role_map.get(fn, "none") for fn in pred_df["filename"]]
        pred_df["is_e1"] = [fn in e1_selected_set for fn in pred_df["filename"]]

        if selected_scope == "Batch All Groups":
            scope_mask = np.ones(len(pred_df), dtype=bool)
            scope_gid = None
        else:
            scope_gid = int(selected_scope.split()[1])
            scope_mask = (pred_df["group_id"].values == scope_gid)

        scope_indices = np.where(scope_mask)[0]
        sel_mask, pred_role = _apply_decision_rule(pred_df, eff_task_key, decision_mode, thresh, budget_k, scope_indices=scope_indices)
        pred_df["is_selected"] = sel_mask
        pred_df["pred_role"] = pred_role

        view_df = pred_df.loc[scope_mask].copy().reset_index(drop=True)

        # ---------------------------------------------------------
        # 3. VISUAL RESULTS & METRICS
        # ---------------------------------------------------------
        st.markdown("---")
        st.markdown("#### 3. Results, Metrics & Visual Frame Gallery")

        inspect_key = f"sup_pilot_inspect_{chosen_session}"
        if inspect_key not in st.session_state:
            st.session_state[inspect_key] = None
        if st.session_state[inspect_key]:
            insp_fn = st.session_state[inspect_key]
            insp_path = os.path.join(cand_img_dir, insp_fn)
            if os.path.exists(insp_path):
                row_info = pred_df[pred_df["filename"] == insp_fn].iloc[0]
                st.markdown(
                    f"<div style='background-color:#18181b; padding:10px 16px; border-radius:10px; border:2px solid #10b981; margin-bottom:10px;'>"
                    f"<b style='color:#10b981;'>Native Full-Resolution Inspection:</b> <code>{insp_fn}</code> | "
                    f"Group <b>{int(row_info['group_id'])}</b> (pos {int(row_info['pos_in_group'])+1}/{int(row_info['group_len'])}) | "
                    f"<code>P(kf)={row_info['prob_kf']:.3f}</code> | Pred: <code>{row_info['pred_role']}</code> | "
                    f"GT: <code>{row_info['gt_role']}</code> | Frozen E1: <code>{row_info['is_e1']}</code>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.image(Image.open(insp_path), use_container_width=True)
                if row_info["ocr_preview"]:
                    st.caption(f"OCR Snippet: `{row_info['ocr_preview']}`")
                if st.button("✕ Close Full Preview", key=f"close_sup_insp_{chosen_session}", use_container_width=True):
                    st.session_state[inspect_key] = None
                    st.rerun()
                st.markdown("---")

        tot_in = len(view_df)
        tot_sel = int(view_df["is_selected"].sum())
        comp_pct = (1.0 - (tot_sel / max(tot_in, 1))) * 100.0
        e1_in_scope = int(view_df["is_e1"].sum())
        overlap_e1 = int((view_df["is_selected"] & view_df["is_e1"]).sum())

        if has_gt:
            m_sup = _compute_gt_metrics(view_df, "is_selected")
            m_e1 = _compute_gt_metrics(view_df, "is_e1")
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("Frames in Scope", tot_in)
            with c2:
                st.metric("Model Selected", tot_sel, delta=f"{comp_pct:.1f}% compressed")
            with c3:
                st.metric("Precision", f"{m_sup['Precision']*100:.1f}%", delta=f"TP={m_sup['TP']} / FP={m_sup['FP']}")
            with c4:
                st.metric("Recall", f"{m_sup['Recall']*100:.1f}%", delta=f"Missed FN={m_sup['FN']}", delta_color="inverse")
            with c5:
                st.metric("F1 vs Frozen E1", f"{m_sup['F1']:.3f}", delta=f"{m_sup['F1'] - m_e1['F1']:+.3f} vs E1 ({m_e1['F1']:.3f})")

            with st.expander("📊 Confusion Matrix, Role Recall & E1 Benchmark", expanded=False):
                cm_col1, cm_col2 = st.columns(2)
                with cm_col1:
                    st.markdown("**Binary Confusion Matrix (Scope)**")
                    cm_df = pd.DataFrame(
                        [[m_sup["TN"], m_sup["FP"]], [m_sup["FN"], m_sup["TP"]]],
                        index=["True Non-KF", "True GT Keyframe"],
                        columns=["Pred Pruned", "Pred Keyframe"],
                    )
                    st.dataframe(cm_df, use_container_width=True)
                with cm_col2:
                    st.markdown("**Role-Wise Breakdown vs Frozen E1**")
                    fin_r_s = f"{m_sup['Final_Rec']*100:.1f}%" if m_sup["Final_Rec"] is not None else "N/A"
                    st_r_s = f"{m_sup['State_Rec']*100:.1f}%" if m_sup["State_Rec"] is not None else "N/A"
                    fin_r_e1 = f"{m_e1['Final_Rec']*100:.1f}%" if m_e1["Final_Rec"] is not None else "N/A"
                    st_r_e1 = f"{m_e1['State_Rec']*100:.1f}%" if m_e1["State_Rec"] is not None else "N/A"
                    comp_summary = pd.DataFrame([
                        {"Method": ckpt_tag, "K": m_sup["Pred_K"], "TP": m_sup["TP"], "FP": m_sup["FP"], "FN": m_sup["FN"], "P": round(m_sup["Precision"], 3), "R": round(m_sup["Recall"], 3), "F1": round(m_sup["F1"], 3), "Final_R": fin_r_s, "State_R": st_r_s},
                        {"Method": "Frozen E1", "K": m_e1["Pred_K"], "TP": m_e1["TP"], "FP": m_e1["FP"], "FN": m_e1["FN"], "P": round(m_e1["Precision"], 3), "R": round(m_e1["Recall"], 3), "F1": round(m_e1["F1"], 3), "Final_R": fin_r_e1, "State_R": st_r_e1},
                    ])
                    st.dataframe(comp_summary, use_container_width=True)
        else:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Frames in Scope", tot_in)
            with c2:
                st.metric("Model Selected", tot_sel, delta=f"-{tot_in - tot_sel} pruned")
            with c3:
                st.metric("Compression", f"{comp_pct:.1f}%")
            with c4:
                st.metric("Overlap with Frozen E1", f"{overlap_e1} / {e1_in_scope}", help=f"Frozen E1 selected {e1_in_scope} frames in scope.")

        if eff_task_key == "3cls":
            n_fin_p = int((view_df["is_selected"] & (view_df["pred_role"] == "final")).sum())
            n_st_p = int((view_df["is_selected"] & (view_df["pred_role"] == "state")).sum())
            st.caption(f"Predicted Role Breakdown: **{n_fin_p} `final`** | **{n_st_p} `state`**")

        # Score timeline curve
        with st.expander("📈 Frame Probability Trajectory Across Sequence", expanded=(scope_gid is not None)):
            chart_df = pd.DataFrame({"P(keyframe)": view_df["prob_kf"].values})
            if eff_task_key == "3cls":
                chart_df["P(state)"] = view_df["prob_state"].values
                chart_df["P(final)"] = view_df["prob_final"].values
            if has_gt:
                chart_df["GT Keyframe"] = view_df["gt_role"].isin(["state", "final"]).astype(float).values
            st.line_chart(chart_df, height=220)

        col_layout = st.radio("Gallery Columns per Row", [3, 4, 6], index=1, horizontal=True, key=f"sup_pilot_cols_{chosen_session}")
        display_fmt = st.radio(
            "Output Display Format",
            [
                f"Visual Keyframe Gallery (Selected {tot_sel} Chronologically)",
                "Group-by-Group Visual Sequence Cards",
                "Per-Frame Probability & Audit Table",
            ],
            index=0,
            horizontal=True,
            key=f"sup_pilot_disp_{chosen_session}",
        )

        if "Visual Keyframe Gallery" in display_fmt:
            sel_df = view_df[view_df["is_selected"]].sort_values(["timestamp_sec", "group_id", "pos_in_group"], kind="mergesort").reset_index(drop=True)
            if sel_df.empty:
                st.warning("Zero frames selected under the current threshold/budget.")
            else:
                st.markdown(f"##### Full Chronological Selected Sequence ({len(sel_df)} Frames)")
                PAGE_SZ = 36
                if len(sel_df) > PAGE_SZ:
                    n_pages = int(np.ceil(len(sel_df) / PAGE_SZ))
                    page_idx = st.selectbox(f"Gallery Page ({PAGE_SZ} frames/page)", list(range(1, n_pages + 1)), index=0, key=f"sup_chron_pg_{chosen_session}")
                    sel_page = sel_df.iloc[(page_idx - 1) * PAGE_SZ : page_idx * PAGE_SZ]
                else:
                    sel_page = sel_df
                _render_supervised_group_gallery(sel_page, cand_img_dir, has_gt, show_e1_overlay, col_layout, inspect_key, tab_prefix="chron")
        elif "Group-by-Group" in display_fmt:
            grouped_list = list(view_df.groupby("group_id", sort=False))
            GRP_PAGE_SZ = 8
            if len(grouped_list) > GRP_PAGE_SZ:
                n_gpages = int(np.ceil(len(grouped_list) / GRP_PAGE_SZ))
                gpage_idx = st.selectbox(f"Group Page ({GRP_PAGE_SZ} groups/page, total {len(grouped_list)} groups)", list(range(1, n_gpages + 1)), index=0, key=f"sup_grp_pg_{chosen_session}")
                grouped_slice = grouped_list[(gpage_idx - 1) * GRP_PAGE_SZ : gpage_idx * GRP_PAGE_SZ]
            else:
                grouped_slice = grouped_list
            for gid, gdf in grouped_slice:
                orig_g = next((g for g in active_groups if int(g["group_id"]) == int(gid)), None)
                span_str = f"{orig_g['start_timestamp']} -> {orig_g['end_timestamp']}" if orig_g else ""
                g_sel = int(gdf["is_selected"].sum())
                g_tot = len(gdf)
                gt_pill = ""
                if has_gt:
                    gm = _compute_gt_metrics(gdf, "is_selected")
                    gt_pill = f"<span style='background:#27272a; padding:2px 8px; border-radius:10px; font-size:0.75rem;'>GT={gm['GT_Total']} | TP=<b>{gm['TP']}</b> FP=<b>{gm['FP']}</b> FN=<b>{gm['FN']}</b></span>"
                st.markdown(
                    f"<div style='background-color:#141414; padding:8px 14px; border-radius:6px; border:1px solid #27272a; border-left:4px solid #38bdf8; margin-top:12px; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center;'>"
                    f"<span><b style='color:#38bdf8;'>Group {int(gid)}</b> &nbsp;|&nbsp; <code>{span_str}</code> &nbsp;|&nbsp; "
                    f"Selected: <b>{g_sel} / {g_tot}</b></span>{gt_pill}</div>",
                    unsafe_allow_html=True,
                )
                _render_supervised_group_gallery(gdf, cand_img_dir, has_gt, show_e1_overlay, col_layout, inspect_key, tab_prefix=f"g{int(gid)}")
        else:
            audit_cols = ["group_id", "pos_in_group", "group_len", "filename", "timestamp_str", "is_selected", "pred_role", "prob_kf", "prob_state", "prob_final", "gt_role", "is_e1", "prev_d_ssim", "next_dt_sec", "num_tokens", "ocr_preview"]
            st.dataframe(view_df[audit_cols], use_container_width=True)

        export_df = view_df[["uid", "group_id", "filename", "timestamp_str", "is_selected", "pred_role", "prob_kf", "prob_state", "prob_final", "gt_role", "is_e1"]]
        st.download_button(
            "📥 Download Predictions CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{chosen_session}_{ckpt_tag}_{eff_task_key}_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # -------------------------------------------------------------
    # COMPARE ALL CORE MODELS + FROZEN E1 SIDE-BY-SIDE
    # -------------------------------------------------------------
    else:
        c_cmp1, c_cmp2, c_cmp3 = st.columns([1.3, 1.3, 1.0])
        with c_cmp1:
            selected_scope = st.selectbox("Comparison Scope", scope_opts, index=0, key=f"sup_cmp_scope_{chosen_session}")
        with c_cmp2:
            cmp_rule = st.selectbox("Decision Rule Across Models", ["Top-K Matched to Frozen E1 Budget", "Default Classifier Threshold (0.50 / Argmax)"], index=0, key="sup_cmp_rule")
        with c_cmp3:
            col_layout = st.radio("Cols / Row", [3, 4, 6], index=1, horizontal=True, key="sup_cmp_cols")

        if selected_scope == "Batch All Groups":
            scope_mask = np.ones(len(df_feat), dtype=bool)
        else:
            gid_pick = int(selected_scope.split()[1])
            scope_mask = (df_feat["group_id"].values == gid_pick)

        e1_scope_k = max(1, int(sum(fn in e1_selected_set for fn in df_feat.loc[scope_mask, "filename"])))

        suite = [
            ("BiGRU Offline (3Cls)", "GRU", "BiDir + OfflineCompact (72d | Best Overall)", "3cls"),
            ("BiLSTM Offline+ViT16 (3Cls)", "LSTM", "BiDir + OfflinePlusViT16 (88d | Best K=254 Recall)", "3cls"),
            ("CNN+GRU Frozen (3Cls)", "CNN + GRU", "Frozen Backbone (Proj + BiGRU + Head | Best Visual K=126 F1)", "3cls"),
            ("CNN+LSTM Frozen (3Cls)", "CNN + LSTM", "Frozen Backbone (Proj + BiLSTM + Head | Best Visual K=254 & Coding)", "3cls"),
            ("ViT+GRU Frozen (3Cls)", "ViT + GRU", "Frozen Backbone (Proj + BiGRU + Head | Best Visual Macro-F1)", "3cls"),
            ("ViT+GRU Partial-FT (3Cls)", "ViT + GRU", "Partial Fine-Tuned (Block11 + BiGRU | Best Visual Final-F1)", "3cls"),
            ("CNN Frozen (3Cls)", "CNN", "Frozen Backbone (Head Only | Best Standalone CNN F1)", "3cls"),
            ("ViT Partial-FT (3Cls)", "ViT", "Partial Fine-Tuned (Block11 + LayerNorm + Head)", "3cls"),
            ("BiGRU Offline (Bin)", "GRU", "BiDir + OfflineCompact (72d | Best Overall)", "bin"),
            ("XGBoost Offline (Bin)", "XGBoost", "Frame + OfflineCompact (72d | Offline Tree)", "bin"),
            ("Uni-GRU Causal (Bin)", "GRU", "UniDir + CausalCompact (46d | Strictly Causal 0..t)", "bin"),
        ]

        comp_rows = []
        pred_dfs = {}
        for disp_name, arch_i, reg_i, t_i in suite:
            _, fcfg_i, cpath_i, _ = _parse_regime_to_ckpt(arch_i, reg_i, t_i)
            if not cpath_i.exists():
                continue
            if arch_i in VISUAL_ARCH_META:
                pdf = _run_visual_checkpoint_inference(df_feat, chosen_session, cand_img_dir, cpath_i)
            else:
                pdf = _run_checkpoint_inference(df_feat, vit_mat, preprocs, arch_i, fcfg_i, cpath_i, t_i)
            pdf["gt_role"] = [gt_role_map.get(fn, "none") for fn in pdf["filename"]]
            pdf["is_e1"] = [fn in e1_selected_set for fn in pdf["filename"]]
            rule_str = "Top-K" if "Top-K" in cmp_rule else ("Argmax" if t_i == "3cls" else "Threshold")
            sm, pr = _apply_decision_rule(pdf, t_i, rule_str, 0.50, e1_scope_k, scope_indices=np.where(scope_mask)[0])
            pdf["is_selected"] = sm
            pdf["pred_role"] = pr
            sub_pdf = pdf.loc[scope_mask].copy().reset_index(drop=True)
            pred_dfs[disp_name] = sub_pdf

            ov_e1 = int((sub_pdf["is_selected"] & sub_pdf["is_e1"]).sum())
            row_d = {"Method": disp_name, "Selected_K": int(sub_pdf["is_selected"].sum()), "Overlap_E1": f"{ov_e1}/{e1_scope_k}"}
            if has_gt:
                gm = _compute_gt_metrics(sub_pdf, "is_selected")
                row_d.update({
                    "TP": gm["TP"], "FP": gm["FP"], "FN": gm["FN"],
                    "Prec": round(gm["Precision"], 3), "Rec": round(gm["Recall"], 3), "F1": round(gm["F1"], 3),
                })
            comp_rows.append(row_d)

        # Add Frozen E1 reference row
        e1_sub = df_feat.loc[scope_mask, ["filename"]].copy()
        e1_sub["gt_role"] = [gt_role_map.get(fn, "none") for fn in e1_sub["filename"]]
        e1_sub["is_e1"] = [fn in e1_selected_set for fn in e1_sub["filename"]]
        e1_row = {"Method": "Frozen L2.2 E1 (Prod)", "Selected_K": e1_scope_k, "Overlap_E1": f"{e1_scope_k}/{e1_scope_k}"}
        if has_gt:
            em = _compute_gt_metrics(e1_sub, "is_e1")
            e1_row.update({"TP": em["TP"], "FP": em["FP"], "FN": em["FN"], "Prec": round(em["Precision"], 3), "Rec": round(em["Recall"], 3), "F1": round(em["F1"], 3)})
        comp_rows.append(e1_row)

        st.markdown("##### Side-by-Side Comparison Matrix (Live Checkpoints vs Frozen E1)")
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

        inspect_key = f"sup_pilot_inspect_cmp_{chosen_session}"
        if inspect_key not in st.session_state:
            st.session_state[inspect_key] = None
        if st.session_state[inspect_key]:
            insp_fn = st.session_state[inspect_key]
            insp_path = os.path.join(cand_img_dir, insp_fn)
            if os.path.exists(insp_path):
                st.image(Image.open(insp_path), caption=insp_fn, use_container_width=True)
                if st.button("✕ Close Preview", key=f"close_cmp_{chosen_session}"):
                    st.session_state[inspect_key] = None
                    st.rerun()

        if pred_dfs:
            tabs = st.tabs(list(pred_dfs.keys()))
            CMP_PAGE_SZ = 24
            for idx, mname in enumerate(pred_dfs.keys()):
                with tabs[idx]:
                    mdf = pred_dfs[mname]
                    sel_only = mdf[mdf["is_selected"]].sort_values(["timestamp_sec", "group_id", "pos_in_group"], kind="mergesort").reset_index(drop=True)
                    st.caption(f"**{mname}** — Showing **{len(sel_only)}** selected frames in scope.")
                    if selected_scope == "Batch All Groups":
                        if len(sel_only) > CMP_PAGE_SZ:
                            n_cp = int(np.ceil(len(sel_only) / CMP_PAGE_SZ))
                            cp_idx = st.selectbox(f"Page ({CMP_PAGE_SZ}/page)", list(range(1, n_cp + 1)), index=0, key=f"cmp_pg_{chosen_session}_{idx}")
                            sel_show = sel_only.iloc[(cp_idx - 1) * CMP_PAGE_SZ : cp_idx * CMP_PAGE_SZ]
                        else:
                            sel_show = sel_only
                        _render_supervised_group_gallery(sel_show, cand_img_dir, has_gt, True, col_layout, inspect_key, tab_prefix=f"cmp{idx}")
                    else:
                        _render_supervised_group_gallery(mdf, cand_img_dir, has_gt, True, col_layout, inspect_key, tab_prefix=f"cmpg{idx}")
