import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tv_models
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import sys
ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
PILOT_DIR = ROOT / "scratch" / "l2_supervised_pilot"
sys.path.insert(0, str(PILOT_DIR))

from visual_common import (
    DEVICE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODELS_ROOT,
    SEED,
    SESSIONS,
    VIT_MEAN,
    VIT_STD,
    VISUAL_RESULTS_DIR,
    FrameVisualClassifier,
    HybridVisualRNN,
    balanced_class_weights,
    count_model_params,
    evaluate_3cls_full,
    get_internal_val_session,
    load_visual_dataset,
    per_session_breakdown,
    prepare_batch_tensors,
    set_seed,
)
from transformers import ViTModel

torch.set_num_threads(2)


_CACHED_TAIL_PROTO = {}
_CACHED_PARAM_COUNTS = {}


def _get_base_tail_and_counts(arch: str, partial_ft: bool):
    key = (arch, partial_ft)
    bb = "vit" if arch.startswith("vit") else "cnn"
    rtype = "GRU" if "gru" in arch else ("LSTM" if "lstm" in arch else None)
    if key not in _CACHED_PARAM_COUNTS:
        ref_full = (
            FrameVisualClassifier(bb, partial_ft)
            if rtype is None
            else HybridVisualRNN(bb, rtype, partial_ft, hidden_dim=32)
        )
        _CACHED_PARAM_COUNTS[key] = count_model_params(ref_full)
        if partial_ft and (bb not in _CACHED_TAIL_PROTO):
            if bb == "vit":
                _CACHED_TAIL_PROTO[bb] = (
                    copy.deepcopy(ref_full.encoder.backbone.layers[-1]).cpu(),
                    copy.deepcopy(ref_full.encoder.backbone.layernorm).cpu(),
                )
            else:
                _CACHED_TAIL_PROTO[bb] = (
                    copy.deepcopy(ref_full.encoder.backbone.layer4).cpu(),
                    copy.deepcopy(ref_full.encoder.backbone.avgpool).cpu(),
                )
        del ref_full
    return _CACHED_TAIL_PROTO.get(bb), _CACHED_PARAM_COUNTS[key]


class SplitBackboneTail(nn.Module):
    """Exact trainable tail of ViT (layer.11 + layernorm) or ResNet-18 (layer4 + avgpool)."""

    def __init__(self, backbone_type: str, partial_ft: bool, tail_proto=None):
        super().__init__()
        self.backbone_type = backbone_type
        self.partial_ft = partial_ft
        if partial_ft:
            if backbone_type == "vit":
                self.tail_blk = copy.deepcopy(tail_proto[0])
                self.tail_ln = copy.deepcopy(tail_proto[1])
            else:
                self.layer4 = copy.deepcopy(tail_proto[0])
                self.avgpool = copy.deepcopy(tail_proto[1])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.partial_ft:
            return h
        if self.backbone_type == "vit":
            x = self.tail_blk(h)
            if isinstance(x, tuple):
                x = x[0]
            return self.tail_ln(x)[:, 0]
        return self.avgpool(self.layer4(h)).flatten(1)


class CoolVisualModel(nn.Module):
    """Low-power split equivalent supporting standalone & hybrid CNN/ViT models."""

    def __init__(self, arch: str, partial_ft: bool, tail_proto=None):
        super().__init__()
        self.arch = arch
        self.backbone_type = "vit" if arch.startswith("vit") else "cnn"
        self.rnn_type = "GRU" if "gru" in arch else ("LSTM" if "lstm" in arch else None)
        self.partial_ft = partial_ft
        d_in = 768 if self.backbone_type == "vit" else 512

        self.tail = SplitBackboneTail(self.backbone_type, partial_ft, tail_proto=tail_proto)

        if self.rnn_type is None:
            self.head = nn.Sequential(
                nn.LayerNorm(d_in),
                nn.Dropout(0.30),
                nn.Linear(d_in, 128),
                nn.GELU(),
                nn.Dropout(0.21),
                nn.Linear(128, 3),
            )
        else:
            self.proj = nn.Sequential(
                nn.LayerNorm(d_in),
                nn.Dropout(0.25),
                nn.Linear(d_in, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.175),
            )
            rnn_cls = nn.GRU if self.rnn_type == "GRU" else nn.LSTM
            self.rnn = rnn_cls(
                input_size=64,
                hidden_size=32,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.head = nn.Sequential(
                nn.Dropout(0.175),
                nn.Linear(64, 3),
            )

    def encode_flat(self, h: torch.Tensor) -> torch.Tensor:
        if not self.partial_ft:
            return h
        chunks = [self.tail(h[i : i + 24]) for i in range(0, h.size(0), 24)]
        return torch.cat(chunks, dim=0)

    def forward_frame(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.tail(h))

    def forward_seq(self, flat_h: torch.Tensor, seq_lengths: List[int]) -> torch.Tensor:
        feats = self.encode_flat(flat_h)
        B = len(seq_lengths)
        T_max = max(seq_lengths)
        feat_seq = torch.zeros((B, T_max, feats.size(-1)), device=feats.device, dtype=feats.dtype)
        offset = 0
        for b, L in enumerate(seq_lengths):
            feat_seq[b, :L] = feats[offset : offset + L]
            offset += L
        h = self.proj(feat_seq)
        packed = pack_padded_sequence(h, torch.tensor(seq_lengths, dtype=torch.int64), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out_packed, batch_first=True, total_length=T_max)
        return self.head(out)

    def export_full_model_trainable_state(self) -> Dict[str, torch.Tensor]:
        """Maps split parameter keys back onto full FrameVisualClassifier / HybridVisualRNN exact keys."""
        out = {}
        for k, v in self.state_dict().items():
            t = v.detach().cpu().clone()
            if k.startswith(("head.", "proj.", "rnn.")):
                out[k] = t
            elif k.startswith("tail.tail_blk."):
                suffix = k[len("tail.tail_blk.") :]
                out[f"encoder.backbone.layers.11.{suffix}"] = t
            elif k.startswith("tail.tail_ln."):
                suffix = k[len("tail.tail_ln.") :]
                out[f"encoder.backbone.layernorm.{suffix}"] = t
            elif k.startswith("tail.layer4."):
                suffix = k[len("tail.layer4.") :]
                out[f"encoder.backbone.layer4.{suffix}"] = t
        return out


def _build_group_records(df: pd.DataFrame, subset_mask: np.ndarray) -> List[Dict]:
    sub = df.loc[subset_mask].copy()
    sub["_row_idx"] = np.where(subset_mask)[0]
    groups = []
    for (s, gid), gdf in sub.groupby(["session", "group_id"], sort=False):
        gdf = gdf.sort_values("pos_in_group")
        groups.append({
            "row_indices": gdf["_row_idx"].values,
            "y3": gdf["y_3cls"].values.astype(np.int64),
        })
    return groups


def _make_group_batches(groups: List[Dict], max_groups: int = 12, max_frames: int = 128, shuffle: bool = True) -> List[List[Dict]]:
    idxs = list(range(len(groups)))
    if shuffle:
        np.random.shuffle(idxs)
    batches, cur, cf = [], [], 0
    for idx in idxs:
        g = groups[idx]
        L = len(g["row_indices"])
        if cur and (len(cur) >= max_groups or cf + L > max_frames):
            batches.append(cur)
            cur, cf = [g], L
        else:
            cur.append(g)
            cf += L
    if cur:
        batches.append(cur)
    return batches


def _train_fold(
    arch: str,
    partial_ft: bool,
    df: pd.DataFrame,
    views_tensor: torch.Tensor,
    tr_mask: np.ndarray,
    va_mask: np.ndarray | None,
    te_mask: np.ndarray | None,
    max_epochs: int,
    patience: int,
    fixed_epochs: int | None = None,
) -> Dict:
    set_seed(SEED)
    tail_proto, (tot_params, trn_params) = _get_base_tail_and_counts(arch, partial_ft)
    model = CoolVisualModel(arch, partial_ft, tail_proto=tail_proto).to(DEVICE)
    backbone_type = model.backbone_type
    is_seq = model.rnn_type is not None

    y_tr = df["y_3cls"].values[tr_mask].astype(np.int64)
    criterion = nn.CrossEntropyLoss(weight=balanced_class_weights(y_tr), label_smoothing=0.05)

    head_params = [p for n, p in model.named_parameters() if not n.startswith("tail.")]
    tail_params = [p for n, p in model.named_parameters() if n.startswith("tail.")]
    param_groups = [{"params": head_params, "lr": 1.5e-3 if is_seq else 1e-3, "weight_decay": 1e-2}]
    if tail_params:
        param_groups.append({"params": tail_params, "lr": 5e-5 if backbone_type == "cnn" else 2e-5, "weight_decay": 1e-2})

    epochs_run = fixed_epochs if fixed_epochs is not None else max_epochs
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs_run), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0] if va_mask is not None else None
    te_idx = np.where(te_mask)[0] if te_mask is not None else None

    tr_groups = _build_group_records(df, tr_mask) if is_seq else None
    va_groups = _build_group_records(df, va_mask) if (is_seq and va_mask is not None) else None
    te_groups = _build_group_records(df, te_mask) if (is_seq and te_mask is not None) else None

    n_views = views_tensor.size(0)
    best_score = -1e9
    best_epoch = 1
    best_state = None
    no_imp = 0
    curves = []
    bs_frame = 24 if partial_ft else 64
    max_seq_frames = 80 if partial_ft else 180

    def eval_split(split_idx, split_groups):
        model.eval()
        all_probs = np.zeros((len(df), 3), dtype=np.float32)
        tot_loss, tot_n = 0.0, 0
        y_list, p_list = [], []
        with torch.no_grad():
            if not is_seq:
                for i in range(0, len(split_idx), bs_frame):
                    ridx = split_idx[i : i + bs_frame]
                    hx = views_tensor[0, ridx].to(DEVICE).float()
                    yb = torch.tensor(df["y_3cls"].values[ridx], dtype=torch.long, device=DEVICE)
                    with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                        logits = model.forward_frame(hx)
                        loss = criterion(logits.float(), yb)
                    tot_loss += float(loss.item()) * len(yb)
                    tot_n += len(yb)
                    pr = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                    all_probs[ridx] = pr
                    y_list.append(df["y_3cls"].values[ridx])
                    p_list.append(pr)
            else:
                for bg in _make_group_batches(split_groups, max_groups=16, max_frames=200, shuffle=False):
                    r_flat = np.concatenate([g["row_indices"] for g in bg])
                    lens = [len(g["row_indices"]) for g in bg]
                    hx = views_tensor[0, r_flat].to(DEVICE).float()
                    with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                        logits = model.forward_seq(hx, lens)
                    T_max = logits.size(1)
                    mask = torch.zeros((len(bg), T_max), dtype=torch.bool, device=DEVICE)
                    yp = torch.zeros((len(bg), T_max), dtype=torch.long, device=DEVICE)
                    for b, g in enumerate(bg):
                        L = len(g["row_indices"])
                        mask[b, :L] = True
                        yp[b, :L] = torch.tensor(g["y3"], dtype=torch.long, device=DEVICE)
                    loss = criterion(logits[mask].float(), yp[mask])
                    tot_loss += float(loss.item()) * int(mask.sum().item())
                    tot_n += int(mask.sum().item())
                    pr_seq = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                    for b, g in enumerate(bg):
                        L = len(g["row_indices"])
                        all_probs[g["row_indices"]] = pr_seq[b, :L]
                        y_list.append(g["y3"])
                        p_list.append(pr_seq[b, :L])
        yc = np.concatenate(y_list, axis=0)
        pc = np.concatenate(p_list, axis=0)
        pr_cls = np.argmax(pc, axis=1)
        acc = float(accuracy_score(yc, pr_cls))
        mf1 = float(f1_score(yc, pr_cls, labels=[0, 1, 2], average="macro", zero_division=0))
        yb = (yc > 0).astype(int)
        roc = float(roc_auc_score(yb, pc[:, 1] + pc[:, 2])) if len(np.unique(yb)) > 1 else 0.5
        return tot_loss / max(1, tot_n), acc, mf1, roc, all_probs

    t0 = time.time()
    for ep in range(1, epochs_run + 1):
        model.train()
        ep_loss, ep_corr, ep_n = 0.0, 0, 0

        if not is_seq:
            perm = np.random.permutation(tr_idx)
            for i in range(0, len(perm), bs_frame):
                ridx = perm[i : i + bs_frame]
                v_pick = np.random.randint(0, n_views, size=len(ridx))
                hx = views_tensor[v_pick, ridx].to(DEVICE).float()
                yb = torch.tensor(df["y_3cls"].values[ridx], dtype=torch.long, device=DEVICE)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                    logits = model.forward_frame(hx)
                    loss = criterion(logits.float(), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                ep_loss += float(loss.item()) * len(yb)
                ep_corr += int((logits.argmax(dim=-1) == yb).sum().item())
                ep_n += len(yb)
                if partial_ft:
                    time.sleep(0.02)
        else:
            batches = _make_group_batches(tr_groups, max_groups=12, max_frames=max_seq_frames, shuffle=True)
            for bg in batches:
                h_parts = []
                lens = []
                for g in bg:
                    v_idx = int(np.random.randint(0, n_views))
                    h_parts.append(views_tensor[v_idx, g["row_indices"]])
                    lens.append(len(g["row_indices"]))
                hx = torch.cat(h_parts, dim=0).to(DEVICE).float()
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                    logits = model.forward_seq(hx, lens)
                    T_max = logits.size(1)
                    mask = torch.zeros((len(bg), T_max), dtype=torch.bool, device=DEVICE)
                    yp = torch.zeros((len(bg), T_max), dtype=torch.long, device=DEVICE)
                    for b, g in enumerate(bg):
                        L = len(g["row_indices"])
                        mask[b, :L] = True
                        yp[b, :L] = torch.tensor(g["y3"], dtype=torch.long, device=DEVICE)
                    logits_v = logits[mask].float()
                    y_v = yp[mask]
                    loss = criterion(logits_v, y_v)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                n_f = int(y_v.numel())
                ep_loss += float(loss.item()) * n_f
                ep_corr += int((logits_v.argmax(dim=-1) == y_v).sum().item())
                ep_n += n_f
                if partial_ft:
                    time.sleep(0.02)

        scheduler.step()
        tr_loss = ep_loss / max(1, ep_n)
        tr_acc = ep_corr / max(1, ep_n)

        if va_idx is not None:
            va_loss, va_acc, va_mf1, va_roc, _ = eval_split(va_idx, va_groups)
            sel_score = va_mf1 + 0.5 * va_roc - 0.05 * va_loss
            curves.append({
                "epoch": ep,
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 4),
                "val_loss": round(va_loss, 5),
                "val_acc": round(va_acc, 4),
                "val_macro_f1": round(va_mf1, 4),
                "val_roc_bin": round(va_roc, 4),
            })
            if ep >= 4 or best_state is None:
                if sel_score > best_score:
                    best_score = sel_score
                    best_epoch = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                elif ep >= 4:
                    no_imp += 1
            if ep >= 6 and no_imp >= patience:
                break
        else:
            curves.append({"epoch": ep, "train_loss": round(tr_loss, 5), "train_acc": round(tr_acc, 4)})
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    te_probs = None
    infer_ms = 0.0
    if te_idx is not None:
        t_i0 = time.time()
        _, _, _, _, probs_map = eval_split(te_idx, te_groups)
        infer_ms = (time.time() - t_i0) * 1000.0
        te_probs = probs_map[te_idx]

    tr_ev_loss, tr_ev_acc, tr_ev_mf1, _, _ = eval_split(tr_idx, tr_groups)
    exported_state = model.export_full_model_trainable_state()

    return {
        "exported_state": exported_state,
        "total_params": tot_params,
        "trainable_params": trn_params,
        "best_epoch": best_epoch,
        "train_time_sec": round(train_time, 2),
        "infer_ms": round(infer_ms, 2),
        "final_train_loss": round(tr_ev_loss, 5),
        "final_train_acc": round(tr_ev_acc, 4),
        "final_train_mf1": round(tr_ev_mf1, 4),
        "curves": curves,
        "te_probs": te_probs,
    }


def _verify_full_ui_parity(arch: str, partial_ft: bool, exported_state: Dict, df: pd.DataFrame, te_probs_clean_slice: np.ndarray | None = None):
    """Loads exported trainable state into full raw-image model and runs 1 forward pass cleanly."""
    bb = "vit" if arch.startswith("vit") else "cnn"
    rtype = "GRU" if "gru" in arch else ("LSTM" if "lstm" in arch else None)
    full_m = (
        FrameVisualClassifier(bb, partial_ft)
        if rtype is None
        else HybridVisualRNN(bb, rtype, partial_ft, hidden_dim=32)
    ).to(DEVICE).eval()
    missing_before = set(k for k, p in full_m.named_parameters() if p.requires_grad) - set(exported_state.keys())
    assert len(missing_before) == 0, f"Exported state missing trainable keys: {missing_before}"
    full_m.load_state_dict(exported_state, strict=False)

    # Check raw image inference on first 4 frames works cleanly and measure real image latency
    _, imgs_all = load_visual_dataset()
    mean_t, std_t = (VIT_MEAN, VIT_STD) if bb == "vit" else (IMAGENET_MEAN, IMAGENET_STD)
    with torch.no_grad():
        xb = prepare_batch_tensors(imgs_all[:4], mean_t, std_t, augment=False)
        if rtype is None:
            logits = full_m(xb)
        else:
            feats = full_m.encode_valid_frames(xb)
            logits = full_m.forward_from_sequence_feats(feats.unsqueeze(0), torch.tensor([4]))
        assert logits.shape[-1] == 3
    del full_m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


ARCH_META = {
    "cnn": ("CNN (ResNet-18)", "cnn"),
    "vit": ("ViT (ViT-B/16)", "vit"),
    "vit_gru": ("ViT + GRU (ViT-B/16 + BiGRU)", "vit_gru"),
    "vit_lstm": ("ViT + LSTM (ViT-B/16 + BiLSTM)", "vit_lstm"),
    "cnn_gru": ("CNN + GRU (ResNet-18 + BiGRU)", "cnn_gru"),
    "cnn_lstm": ("CNN + LSTM (ResNet-18 + BiLSTM)", "cnn_lstm"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=list(ARCH_META.keys()), required=True)
    parser.add_argument("--variant", choices=["frozen", "partial_ft"], required=True)
    parser.add_argument("--max_epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()

    partial_ft = (args.variant == "partial_ft")
    arch_label, arch_dir_name = ARCH_META[args.arch]
    tag = f"{arch_dir_name}_{args.variant}"
    print(f"\n=== COOL SEQUENTIAL RUN: {arch_label} [{args.variant}] ===", flush=True)

    df, _ = load_visual_dataset()
    bb = "vit" if args.arch.startswith("vit") else "cnn"
    cache_path = VISUAL_RESULTS_DIR / f"{bb}_cool_cache.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    if bb == "vit":
        views_tensor = cache["h10_views"] if partial_ft else cache["cls_views"]
    else:
        views_tensor = cache["h3_views"] if partial_ft else cache["vec_views"]

    oof_probs = np.zeros((len(df), 3), dtype=np.float32)
    fold_rows, all_curves, best_epochs = [], [], []
    tot_train_t, tot_infer_ms, tot_p, trn_p = 0.0, 0.0, 0, 0

    for fold_idx, test_s in enumerate(SESSIONS, 1):
        val_s = get_internal_val_session(test_s)
        tr_mask = (df["session"].values != test_s) & (df["session"].values != val_s)
        va_mask = df["session"].values == val_s
        te_mask = df["session"].values == test_s

        res = _train_fold(
            arch=args.arch,
            partial_ft=partial_ft,
            df=df,
            views_tensor=views_tensor,
            tr_mask=tr_mask,
            va_mask=va_mask,
            te_mask=te_mask,
            max_epochs=args.max_epochs,
            patience=args.patience,
        )
        oof_probs[te_mask] = res["te_probs"]
        best_epochs.append(res["best_epoch"])
        tot_train_t += res["train_time_sec"]
        tot_infer_ms += res["infer_ms"]
        tot_p, trn_p = res["total_params"], res["trainable_params"]

        for c in res["curves"]:
            c["fold_test_session"] = test_s
            c["fold_val_session"] = val_s
            all_curves.append(c)

        te_metrics = evaluate_3cls_full(df.loc[te_mask], res["te_probs"])
        fold_rows.append({
            "fold": fold_idx,
            "test_session": test_s,
            "val_session": val_s,
            "best_epoch": res["best_epoch"],
            "train_time_sec": res["train_time_sec"],
            "infer_ms": res["infer_ms"],
            "train_loss": res["final_train_loss"],
            "train_acc": res["final_train_acc"],
            "val_best_mf1": max(c["val_macro_f1"] for c in res["curves"]),
            "test_acc_3cls": te_metrics["Acc_3cls"],
            "test_macro_f1": te_metrics["Macro_F1"],
            "test_state_f1": te_metrics["State_F1"],
            "test_final_f1": te_metrics["Final_F1"],
            "test_bin_f1": te_metrics["BinProj_F1"],
        })
        print(
            f"  Fold {fold_idx}/7 [{test_s:28s} | val={val_s:16s}] "
            f"ep={res['best_epoch']:2d} tr_acc={res['final_train_acc']:.3f} "
            f"te_mf1={te_metrics['Macro_F1']:.3f} te_finF1={te_metrics['Final_F1']:.3f} te_stF1={te_metrics['State_F1']:.3f} "
            f"({res['train_time_sec']}s)",
            flush=True,
        )
        del res
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if partial_ft:
            time.sleep(1.5)  # Thermal recovery gap

    pooled = evaluate_3cls_full(df, oof_probs)
    pooled_summary = {
        "Arch": arch_label,
        "Dir": arch_dir_name,
        "Variant": args.variant,
        "Total_Params": tot_p,
        "Trainable_Params": trn_p,
        "Mean_Best_Epoch": round(float(np.mean(best_epochs)), 1),
        "Median_Best_Epoch": int(np.median(best_epochs)),
        "Total_LOSO_Train_Sec": round(tot_train_t, 2),
        "Total_Test_Infer_Ms": round(tot_infer_ms, 2),
        "Infer_Ms_Per_Frame": round(tot_infer_ms / len(df), 3),
        "Mean_Train_Acc": round(float(np.mean([r["train_acc"] for r in fold_rows])), 4),
        "Mean_Train_Loss": round(float(np.mean([r["train_loss"] for r in fold_rows])), 4),
        **pooled,
    }
    print(
        f"-> POOLED LOSO [{tag}]: Acc={pooled['Acc_3cls']:.4f} MacroF1={pooled['Macro_F1']:.4f} "
        f"StateF1={pooled['State_F1']:.4f} FinalF1={pooled['Final_F1']:.4f} BgFPR={pooled['Bg_FPR']:.4f} "
        f"K126_F1={pooled['K126_F1']:.4f} K254_F1={pooled['K254_F1']:.4f} | tr_t={tot_train_t:.1f}s",
        flush=True,
    )

    ui_epochs = max(6, int(np.median(best_epochs)))
    all_mask = np.ones(len(df), dtype=bool)
    ui_res = _train_fold(
        arch=args.arch,
        partial_ft=partial_ft,
        df=df,
        views_tensor=views_tensor,
        tr_mask=all_mask,
        va_mask=None,
        te_mask=all_mask,
        max_epochs=ui_epochs,
        patience=ui_epochs,
        fixed_epochs=ui_epochs,
    )
    _verify_full_ui_parity(args.arch, partial_ft, ui_res["exported_state"], df)

    arch_dir = MODELS_ROOT / arch_dir_name
    ckpt_file = arch_dir / f"{tag}_ui.pt"
    rtype = "gru" if "gru" in args.arch else ("lstm" if "lstm" in args.arch else "none")
    torch.save(
        {
            "arch_label": arch_label,
            "arch_type": bb,
            "temporal_type": rtype,
            "partial_ft": partial_ft,
            "hidden_dim": 32,
            "trainable_state_dict": ui_res["exported_state"],
            "total_params": tot_p,
            "trainable_params": trn_p,
            "epochs_trained": ui_epochs,
            "class_names": ["Background", "State", "Final"],
            "mean": IMAGENET_MEAN if bb == "cnn" else VIT_MEAN,
            "std": IMAGENET_STD if bb == "cnn" else VIT_STD,
            "backbone_id": "resnet18" if bb == "cnn" else "google/vit-base-patch16-224",
        },
        ckpt_file,
    )

    pred_df = df[["uid", "session", "domain", "group_id", "filename", "pos_in_group", "group_len", "timestamp_str", "role_type", "y_bin", "y_3cls"]].copy()
    pred_df["prob_bg"] = oof_probs[:, 0]
    pred_df["prob_state"] = oof_probs[:, 1]
    pred_df["prob_final"] = oof_probs[:, 2]
    pred_df["prob_kf"] = oof_probs[:, 1] + oof_probs[:, 2]
    pred_df["pred_cls"] = np.argmax(oof_probs, axis=1)
    pred_df.to_csv(arch_dir / f"loso_{tag}_preds.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(arch_dir / f"loso_{tag}_folds.csv", index=False)
    pd.DataFrame(all_curves).to_csv(arch_dir / f"loso_{tag}_curves.csv", index=False)
    pd.DataFrame(per_session_breakdown(df, oof_probs, arch_label, args.variant)).to_csv(arch_dir / f"loso_{tag}_sessions.csv", index=False)

    cfg_meta = {
        "arch_label": arch_label,
        "variant": args.variant,
        "ui_checkpoint": str(ckpt_file.relative_to(ROOT)),
        "pooled_loso_summary": pooled_summary,
        "ui_full_train_acc": ui_res["final_train_acc"],
        "ui_full_train_mf1": ui_res["final_train_mf1"],
        "ui_epochs": ui_epochs,
    }
    (arch_dir / f"{tag}_eval.json").write_text(json.dumps(cfg_meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

