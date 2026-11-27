import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

torch.set_num_threads(2)
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.checkpoint import checkpoint as grad_checkpoint

if "HF_HOME" in os.environ:
    _drive = os.path.splitdrive(os.environ["HF_HOME"])[0]
    if _drive and not os.path.exists(_drive + "\\"):
        os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")

from transformers import ViTModel

import sys

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
PILOT_DIR = ROOT / "scratch" / "l2_supervised_pilot"
MODELS_ROOT = PILOT_DIR / "models"
VISUAL_RESULTS_DIR = PILOT_DIR / "visual_results"
VISUAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
for sub in ["cnn", "vit", "vit_gru", "vit_lstm", "cnn_gru", "cnn_lstm"]:
    (MODELS_ROOT / sub).mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from modules.l2.quality_cache import resolve_candidate_image_dir

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SESSIONS = [
    "slides_AA",
    "linear_algebra_session",
    "matrix-sesson",
    "MATH-SESSION",
    "math_test_frames",
    "CODING_SESSION",
    "coding_test_frames_l1_curated",
]

DOMAIN_MAP = {
    "slides_AA": "Slides",
    "linear_algebra_session": "LinAlg_Matrix",
    "matrix-sesson": "LinAlg_Matrix",
    "MATH-SESSION": "Math",
    "math_test_frames": "Math",
    "CODING_SESSION": "Coding",
    "coding_test_frames_l1_curated": "Coding",
}

CLASS_NAMES = ["Background", "State", "Final"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VIT_MEAN = (0.5, 0.5, 0.5)
VIT_STD = (0.5, 0.5, 0.5)


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_internal_val_session(test_session: str) -> str:
    """Deterministic multi-class validation session drawn strictly from non-test sessions."""
    if test_session in ("MATH-SESSION", "math_test_frames"):
        return "matrix-sesson"
    return "math_test_frames"


def load_visual_dataset() -> Tuple[pd.DataFrame, torch.Tensor]:
    """Loads pilot_dataset.csv and all 1,264 actual RGB images resized cleanly to uint8 [N, 3, 224, 224]."""
    df = pd.read_csv(PILOT_DIR / "pilot_dataset.csv")
    cache_pt = VISUAL_RESULTS_DIR / "images_224_uint8.pt"
    if cache_pt.exists():
        imgs = torch.load(cache_pt, map_location="cpu", weights_only=True)
        if isinstance(imgs, torch.Tensor) and imgs.shape == (len(df), 3, 224, 224):
            return df, imgs

    img_dir_cache = {s: Path(resolve_candidate_image_dir(str(ROOT / "sessions" / s))) for s in SESSIONS}
    tensors = []
    for _, row in df.iterrows():
        p = img_dir_cache[row["session"]] / row["filename"]
        with Image.open(p) as im:
            rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1).copy()
            tensors.append(torch.from_numpy(arr))
    imgs = torch.stack(tensors, dim=0)
    torch.save(imgs, cache_pt)
    return df, imgs


def prepare_batch_tensors(
    imgs_uint8: torch.Tensor,
    mean_tuple: Tuple[float, float, float],
    std_tuple: Tuple[float, float, float],
    augment: bool = False,
    clip_consistent: bool = False,
) -> torch.Tensor:
    """Vectorized GPU conservative non-flipping augmentation + normalization (low CPU overhead)."""
    x = imgs_uint8.to(DEVICE, non_blocking=True).float().div_(255.0)
    if augment:
        N = x.size(0)
        scale = float(np.random.uniform(0.93, 1.0))
        crop_s = int(round(224 * scale))
        if crop_s < 224:
            top = int(np.random.randint(0, 224 - crop_s + 1))
            left = int(np.random.randint(0, 224 - crop_s + 1))
            x = F.interpolate(
                x[:, :, top : top + crop_s, left : left + crop_s],
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )
        if clip_consistent or N == 1:
            bright = float(np.random.uniform(0.92, 1.08))
            contrast = float(np.random.uniform(0.92, 1.08))
            x = torch.clamp((x - 0.5) * contrast + 0.5 + (bright - 1.0) * 0.25, 0.0, 1.0)
        else:
            bright = torch.empty((N, 1, 1, 1), device=DEVICE, dtype=x.dtype).uniform_(0.90, 1.10)
            contrast = torch.empty((N, 1, 1, 1), device=DEVICE, dtype=x.dtype).uniform_(0.90, 1.10)
            x = torch.clamp((x - 0.5) * contrast + 0.5 + (bright - 1.0) * 0.25, 0.0, 1.0)

    mean = torch.tensor(mean_tuple, device=DEVICE, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(std_tuple, device=DEVICE, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


# ---------------------------------------------------------------------------
# MODEL DEFINITIONS
# ---------------------------------------------------------------------------

class StandaloneCNNEncoder(nn.Module):
    """Pretrained ResNet-18 backbone outputting 512-d pooled vector."""

    def __init__(self, partial_ft: bool = False):
        super().__init__()
        rn = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        rn.fc = nn.Identity()
        self.backbone = rn
        self.out_dim = 512
        self.partial_ft = partial_ft
        self._configure_grad()

    def _configure_grad(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.partial_ft:
            for p in self.backbone.layer4.parameters():
                p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.partial_ft:
            self.backbone.eval()
        else:
            # Keep lower BN running stats fixed for small-dataset stability
            for name, m in self.backbone.named_modules():
                if not name.startswith("layer4") and isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.partial_ft:
            with torch.no_grad():
                return self.backbone(x)
        return self.backbone(x)


class StandaloneViTEncoder(nn.Module):
    """Pretrained ViT-B/16 outputting 768-d CLS representation (without uninitialized pooler)."""

    def __init__(self, partial_ft: bool = False):
        super().__init__()
        self.backbone = ViTModel.from_pretrained(
            "google/vit-base-patch16-224",
            add_pooling_layer=False,
            local_files_only=True,
        )
        self.out_dim = 768
        self.partial_ft = partial_ft
        self._configure_grad()

    def _configure_grad(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        if self.partial_ft:
            # Fine-tune final transformer block + final LayerNorm (~7.1M params) in transformers 5.17 ViTModel (.layers, .layernorm)
            for p in self.backbone.layers[-1:].parameters():
                p.requires_grad = True
            for p in self.backbone.layernorm.parameters():
                p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.partial_ft:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.partial_ft:
            with torch.no_grad():
                return self.backbone(pixel_values=x).last_hidden_state[:, 0]
        return self.backbone(pixel_values=x).last_hidden_state[:, 0]


class FrameVisualClassifier(nn.Module):
    """Architectures A & B: Standalone CNN or ViT 3-class frame classifier."""

    def __init__(self, backbone_type: str, partial_ft: bool = False, dropout: float = 0.30):
        super().__init__()
        self.backbone_type = backbone_type
        self.partial_ft = partial_ft
        self.encoder = StandaloneCNNEncoder(partial_ft) if backbone_type == "cnn" else StandaloneViTEncoder(partial_ft)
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
        feats = self.encoder(x)
        return self.head(feats)

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if self._is_trainable_key(k)}

    def _is_trainable_key(self, k: str) -> bool:
        if k.startswith("head."):
            return True
        if not self.partial_ft:
            return False
        if self.backbone_type == "cnn":
            return "layer4." in k
        return ("backbone.layers.11." in k) or ("backbone.layernorm." in k)


class HybridVisualRNN(nn.Module):
    """Architectures C–F: CNN/ViT encoder -> projection -> BiGRU/BiLSTM -> 3-class head."""

    def __init__(
        self,
        backbone_type: str,
        rnn_type: str,
        partial_ft: bool = False,
        hidden_dim: int = 32,
        dropout: float = 0.25,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.backbone_type = backbone_type
        self.rnn_type = rnn_type.upper()
        self.partial_ft = partial_ft
        self.chunk_size = chunk_size
        self.encoder = StandaloneCNNEncoder(partial_ft) if backbone_type == "cnn" else StandaloneViTEncoder(partial_ft)
        d_in = self.encoder.out_dim

        self.proj = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Dropout(dropout),
            nn.Linear(d_in, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
        )
        rnn_cls = nn.GRU if self.rnn_type == "GRU" else nn.LSTM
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

    def _encode_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        return self.encoder(x_chunk)

    def encode_valid_frames(self, flat_imgs: torch.Tensor) -> torch.Tensor:
        N = flat_imgs.size(0)
        if not self.partial_ft:
            with torch.no_grad():
                chunks = [self.encoder(flat_imgs[i : i + 64]) for i in range(0, N, 64)]
                return torch.cat(chunks, dim=0)
        if self.training:
            chunks = [
                grad_checkpoint(self._encode_chunk, flat_imgs[i : i + self.chunk_size], use_reentrant=False)
                for i in range(0, N, self.chunk_size)
            ]
            return torch.cat(chunks, dim=0)
        chunks = [self.encoder(flat_imgs[i : i + 32]) for i in range(0, N, 32)]
        return torch.cat(chunks, dim=0)

    def forward_from_sequence_feats(self, feat_seq: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        T_max = feat_seq.size(1)
        h = self.proj(feat_seq)
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out_packed, batch_first=True, total_length=T_max)
        return self.head(out)

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        trainable_prefixes = ("proj.", "rnn.", "head.")
        out = {}
        for k, v in self.state_dict().items():
            if k.startswith(trainable_prefixes):
                out[k] = v.detach().cpu()
            elif self.partial_ft:
                if self.backbone_type == "cnn" and "layer4." in k:
                    out[k] = v.detach().cpu()
                elif self.backbone_type == "vit" and (
                    "backbone.layers.11." in k or "backbone.layernorm." in k
                ):
                    out[k] = v.detach().cpu()
        return out


# ---------------------------------------------------------------------------
# EVALUATION HELPERS (EXACT PARITY WITH SECTION 10 & PREVIOUS PILOT)
# ---------------------------------------------------------------------------

def count_model_params(model: nn.Module) -> Tuple[int, int]:
    tot = sum(p.numel() for p in model.parameters())
    trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(tot), int(trn)


def evaluate_3cls_full(df: pd.DataFrame, probs: np.ndarray) -> Dict:
    y3 = df["y_3cls"].values.astype(int)
    y_bin = df["y_bin"].values.astype(int)
    preds = np.argmax(probs, axis=1)
    cm = confusion_matrix(y3, preds, labels=[0, 1, 2])
    acc = float(accuracy_score(y3, preds))
    p_per = precision_score(y3, preds, labels=[0, 1, 2], average=None, zero_division=0)
    r_per = recall_score(y3, preds, labels=[0, 1, 2], average=None, zero_division=0)
    f_per = f1_score(y3, preds, labels=[0, 1, 2], average=None, zero_division=0)
    macro_p = float(np.mean(p_per))
    macro_r = float(np.mean(r_per))
    macro_f1 = float(np.mean(f_per))
    weighted_f1 = float(f1_score(y3, preds, labels=[0, 1, 2], average="weighted", zero_division=0))

    bg_fp = int(cm[0, 1] + cm[0, 2])
    bg_fpr = bg_fp / max(1, int((y3 == 0).sum()))

    kf_score = probs[:, 1] + probs[:, 2]
    kf_pred = (preds > 0).astype(int)
    bin_tp = int(((kf_pred == 1) & (y_bin == 1)).sum())
    bin_fp = int(((kf_pred == 1) & (y_bin == 0)).sum())
    bin_fn = int(((kf_pred == 0) & (y_bin == 1)).sum())
    bin_p = bin_tp / (bin_tp + bin_fp) if (bin_tp + bin_fp) else 0.0
    bin_r = bin_tp / (bin_tp + bin_fn) if (bin_tp + bin_fn) else 0.0
    bin_f1 = 2 * bin_p * bin_r / (bin_p + bin_r) if (bin_p + bin_r) else 0.0
    roc_bin = float(roc_auc_score(y_bin, kf_score)) if len(np.unique(y_bin)) > 1 else 0.5
    pr_bin = float(average_precision_score(y_bin, kf_score)) if len(np.unique(y_bin)) > 1 else 0.0

    res = {
        "N": len(df),
        "Acc_3cls": round(acc, 4),
        "Macro_P": round(macro_p, 4),
        "Macro_R": round(macro_r, 4),
        "Macro_F1": round(macro_f1, 4),
        "Weighted_F1": round(weighted_f1, 4),
        "Bg_P": round(float(p_per[0]), 4),
        "Bg_R": round(float(r_per[0]), 4),
        "Bg_F1": round(float(f_per[0]), 4),
        "Bg_FPR": round(bg_fpr, 4),
        "State_P": round(float(p_per[1]), 4),
        "State_R": round(float(r_per[1]), 4),
        "State_F1": round(float(f_per[1]), 4),
        "Final_P": round(float(p_per[2]), 4),
        "Final_R": round(float(r_per[2]), 4),
        "Final_F1": round(float(f_per[2]), 4),
        "Pred_KF_Argmax": int(kf_pred.sum()),
        "BinProj_TP": bin_tp,
        "BinProj_FP": bin_fp,
        "BinProj_FN": bin_fn,
        "BinProj_P": round(bin_p, 4),
        "BinProj_R": round(bin_r, 4),
        "BinProj_F1": round(bin_f1, 4),
        "BinProj_ROC": round(roc_bin, 4),
        "BinProj_PR": round(pr_bin, 4),
        "CM_3x3": cm.tolist(),
    }

    for K in [126, 254]:
        top_idx = np.argsort(kf_score, kind="mergesort")[::-1][:K]
        sel = np.zeros(len(df), dtype=int)
        sel[top_idx] = 1
        tp = int(((sel == 1) & (y_bin == 1)).sum())
        p = tp / K
        r = tp / 126.0
        f1_k = 2 * p * r / (p + r) if (p + r) else 0.0
        fin_r_k = int(((sel == 1) & (y3 == 2)).sum()) / 70.0
        st_r_k = int(((sel == 1) & (y3 == 1)).sum()) / 56.0
        res[f"K{K}_TP"] = tp
        res[f"K{K}_P"] = round(p, 4)
        res[f"K{K}_R"] = round(r, 4)
        res[f"K{K}_F1"] = round(f1_k, 4)
        res[f"K{K}_Final_R"] = round(fin_r_k, 4)
        res[f"K{K}_State_R"] = round(st_r_k, 4)
        for dom in ["Slides", "LinAlg_Matrix", "Math", "Coding"]:
            dm = df["domain"].values == dom
            dtp = int(((sel == 1) & (y_bin == 1) & dm).sum())
            dk = int(((sel == 1) & dm).sum())
            dgt = int(((y_bin == 1) & dm).sum())
            dp = dtp / dk if dk else 0.0
            dr = dtp / dgt if dgt else 0.0
            df1 = 2 * dp * dr / (dp + dr) if (dp + dr) else 0.0
            res[f"K{K}_{dom}_F1"] = round(df1, 4)
            res[f"K{K}_{dom}_TP"] = dtp

    return res


def per_session_breakdown(df: pd.DataFrame, probs: np.ndarray, arch_name: str, variant: str) -> List[Dict]:
    rows = []
    preds = np.argmax(probs, axis=1)
    y3 = df["y_3cls"].values.astype(int)
    y_bin = df["y_bin"].values.astype(int)
    kf_score = probs[:, 1] + probs[:, 2]
    kf_pred = (preds > 0).astype(int)

    for s in SESSIONS:
        m = df["session"].values == s
        sy3, sp3 = y3[m], preds[m]
        syb, spb = y_bin[m], kf_pred[m]
        skfs = kf_score[m]
        tp = int(((spb == 1) & (syb == 1)).sum())
        fp = int(((spb == 1) & (syb == 0)).sum())
        fn = int(((spb == 0) & (syb == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        bin_f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        roc = float(roc_auc_score(syb, skfs)) if len(np.unique(syb)) > 1 else 0.5
        macro_f1 = float(f1_score(sy3, sp3, labels=[0, 1, 2], average="macro", zero_division=0))
        st_f1 = float(f1_score((sy3 == 1).astype(int), (sp3 == 1).astype(int), zero_division=0)) if (sy3 == 1).any() else 0.0
        fin_f1 = float(f1_score((sy3 == 2).astype(int), (sp3 == 2).astype(int), zero_division=0)) if (sy3 == 2).any() else 0.0
        bg_fpr = float(((sy3 == 0) & (sp3 > 0)).sum() / max(1, (sy3 == 0).sum()))
        rows.append({
            "Arch": arch_name,
            "Variant": variant,
            "Session": s,
            "Domain": DOMAIN_MAP[s],
            "N": int(m.sum()),
            "GT": int(syb.sum()),
            "Pred_K": int(spb.sum()),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "Bin_F1": round(bin_f1, 4),
            "Macro_F1": round(macro_f1, 4),
            "State_F1": round(st_f1, 4),
            "Final_F1": round(fin_f1, 4),
            "Bg_FPR": round(bg_fpr, 4),
            "ROC_AUC": round(roc, 4),
        })
    return rows


def balanced_class_weights(y_tr: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y_tr.astype(int), minlength=3).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (3.0 * counts)
    return torch.tensor(w, device=DEVICE, dtype=torch.float32)

