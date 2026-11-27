import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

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


def _build_group_records(df: pd.DataFrame, subset_mask: np.ndarray) -> List[Dict]:
    sub = df.loc[subset_mask].copy()
    sub["_row_idx"] = np.where(subset_mask)[0]
    groups = []
    for (s, gid), gdf in sub.groupby(["session", "group_id"], sort=False):
        gdf = gdf.sort_values("pos_in_group")
        ridx = gdf["_row_idx"].values
        groups.append({
            "session": s,
            "group_id": int(gid),
            "row_indices": ridx,
            "y3": gdf["y_3cls"].values.astype(np.int64),
        })
    return groups


def _make_group_batches(groups: List[Dict], max_groups: int = 12, max_frames: int = 160, shuffle: bool = True) -> List[List[Dict]]:
    idxs = list(range(len(groups)))
    if shuffle:
        np.random.shuffle(idxs)
    batches = []
    cur_batch = []
    cur_frames = 0
    for idx in idxs:
        g = groups[idx]
        L = len(g["row_indices"])
        if cur_batch and (len(cur_batch) >= max_groups or cur_frames + L > max_frames):
            batches.append(cur_batch)
            cur_batch = [g]
            cur_frames = L
        else:
            cur_batch.append(g)
            cur_frames += L
    if cur_batch:
        batches.append(cur_batch)
    return batches


def _forward_group_batch(
    model: HybridVisualRNN,
    batch_groups: List[Dict],
    imgs_all: torch.Tensor,
    mean_t,
    std_t,
    augment: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encodes chronological frames per group, packs sequences, and returns logits & targets on valid positions."""
    B = len(batch_groups)
    lengths = torch.tensor([len(g["row_indices"]) for g in batch_groups], dtype=torch.int64)
    T_max = int(lengths.max().item())

    flat_img_list = []
    for g in batch_groups:
        g_imgs = imgs_all[g["row_indices"]]
        flat_img_list.append(
            prepare_batch_tensors(g_imgs, mean_t, std_t, augment=augment, clip_consistent=augment)
        )
    flat_imgs = torch.cat(flat_img_list, dim=0)

    with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
        flat_feats = model.encode_valid_frames(flat_imgs)
        D = flat_feats.size(-1)
        feat_seq = torch.zeros((B, T_max, D), device=DEVICE, dtype=flat_feats.dtype)
        y3_pad = torch.zeros((B, T_max), device=DEVICE, dtype=torch.long)
        mask_pad = torch.zeros((B, T_max), device=DEVICE, dtype=torch.bool)

        offset = 0
        for b, g in enumerate(batch_groups):
            L = len(g["row_indices"])
            feat_seq[b, :L] = flat_feats[offset : offset + L]
            y3_pad[b, :L] = torch.tensor(g["y3"], device=DEVICE, dtype=torch.long)
            mask_pad[b, :L] = True
            offset += L

        logits = model.forward_from_sequence_feats(feat_seq, lengths)

    return logits, y3_pad, mask_pad, lengths


def _eval_group_split(
    model: HybridVisualRNN,
    groups: List[Dict],
    imgs_all: torch.Tensor,
    total_rows: int,
    mean_t,
    std_t,
    criterion: nn.Module,
) -> Tuple[float, float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    batches = _make_group_batches(groups, max_groups=16, max_frames=200, shuffle=False)
    tot_loss = 0.0
    tot_frames = 0
    probs_map = np.zeros((total_rows, 3), dtype=np.float32)
    valid_y3 = []
    valid_probs = []
    valid_ridx = []

    with torch.no_grad():
        for bg in batches:
            logits, y3_pad, mask_pad, lengths = _forward_group_batch(model, bg, imgs_all, mean_t, std_t, augment=False)
            logits_v = logits[mask_pad].float()
            y_v = y3_pad[mask_pad]
            loss = criterion(logits_v, y_v)
            tot_loss += float(loss.item()) * int(y_v.numel())
            tot_frames += int(y_v.numel())

            pr_seq = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for b, g in enumerate(bg):
                L = len(g["row_indices"])
                ridx = g["row_indices"]
                probs_map[ridx] = pr_seq[b, :L]
                valid_ridx.extend(ridx.tolist())
                valid_probs.append(pr_seq[b, :L])
                valid_y3.append(g["y3"])

    y3_cat = np.concatenate(valid_y3, axis=0)
    pr_cat = np.concatenate(valid_probs, axis=0)
    preds = np.argmax(pr_cat, axis=1)
    acc = float(accuracy_score(y3_cat, preds))
    mf1 = float(f1_score(y3_cat, preds, labels=[0, 1, 2], average="macro", zero_division=0))
    yb = (y3_cat > 0).astype(int)
    kf_s = pr_cat[:, 1] + pr_cat[:, 2]
    roc = float(roc_auc_score(yb, kf_s)) if len(np.unique(yb)) > 1 else 0.5
    return tot_loss / max(1, tot_frames), acc, mf1, roc, probs_map, np.array(valid_ridx, dtype=int)


def train_hybrid_fold(
    backbone_type: str,
    rnn_type: str,
    partial_ft: bool,
    df: pd.DataFrame,
    imgs_all: torch.Tensor,
    tr_mask: np.ndarray,
    va_mask: np.ndarray | None,
    te_mask: np.ndarray | None,
    max_epochs: int = 25,
    patience: int = 7,
    fixed_epochs: int | None = None,
) -> Dict:
    set_seed(SEED)
    mean_t, std_t = (IMAGENET_MEAN, IMAGENET_STD) if backbone_type == "cnn" else (VIT_MEAN, VIT_STD)
    chunk_sz = 16 if backbone_type == "vit" else 32
    model = HybridVisualRNN(
        backbone_type=backbone_type,
        rnn_type=rnn_type,
        partial_ft=partial_ft,
        hidden_dim=32,
        dropout=0.25,
        chunk_size=chunk_sz,
    ).to(DEVICE)

    grad_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    saved_param_keys = {k for k in model.trainable_state_dict().keys() if k in dict(model.named_parameters())}
    assert grad_keys == saved_param_keys, f"Trainable dict mismatch! diff={grad_keys ^ saved_param_keys}"

    tr_groups = _build_group_records(df, tr_mask)
    va_groups = _build_group_records(df, va_mask) if va_mask is not None else None
    te_groups = _build_group_records(df, te_mask) if te_mask is not None else None

    y_tr = df["y_3cls"].values[tr_mask].astype(np.int64)
    w_cls = balanced_class_weights(y_tr)
    criterion = nn.CrossEntropyLoss(weight=w_cls, label_smoothing=0.05)

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(("proj.", "rnn.", "head."))]
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    param_groups = [{"params": head_params, "lr": 1.5e-3, "weight_decay": 1e-2}]
    if bb_params:
        bb_lr = 5e-5 if backbone_type == "cnn" else 2e-5
        param_groups.append({"params": bb_params, "lr": bb_lr, "weight_decay": 1e-2})

    epochs_run = fixed_epochs if fixed_epochs is not None else max_epochs
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs_run), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_score = -1e9
    best_epoch = 1
    best_state = None
    no_imp = 0
    curves = []
    batch_frame_cap = 110 if (partial_ft and backbone_type == "vit") else 160

    t0 = time.time()
    for ep in range(1, epochs_run + 1):
        model.train()
        batches = _make_group_batches(tr_groups, max_groups=12, max_frames=batch_frame_cap, shuffle=True)
        ep_loss = 0.0
        ep_correct = 0
        ep_frames = 0

        for bg in batches:
            optimizer.zero_grad(set_to_none=True)
            logits, y3_pad, mask_pad, _ = _forward_group_batch(model, bg, imgs_all, mean_t, std_t, augment=True)
            logits_v = logits[mask_pad].float()
            y_v = y3_pad[mask_pad]
            loss = criterion(logits_v, y_v)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            n_f = int(y_v.numel())
            ep_loss += float(loss.item()) * n_f
            ep_correct += int((logits_v.argmax(dim=-1) == y_v).sum().item())
            ep_frames += n_f

        scheduler.step()
        tr_loss = ep_loss / max(1, ep_frames)
        tr_acc = ep_correct / max(1, ep_frames)

        if va_groups is not None:
            va_loss, va_acc, va_mf1, va_roc, _, _ = _eval_group_split(model, va_groups, imgs_all, len(df), mean_t, std_t, criterion)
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
                    best_state = {k: v.detach().cpu().clone() for k, v in model.trainable_state_dict().items()}
                    no_imp = 0
                elif ep >= 4:
                    no_imp += 1
            if ep >= 6 and no_imp >= patience:
                break
        else:
            curves.append({"epoch": ep, "train_loss": round(tr_loss, 5), "train_acc": round(tr_acc, 4)})
            best_epoch = ep
            best_state = model.trainable_state_dict()

    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)

    tot_p, trn_p = count_model_params(model)
    te_probs_full = None
    infer_ms = 0.0
    if te_groups is not None:
        t_inf0 = time.time()
        _, _, _, _, probs_map, _ = _eval_group_split(model, te_groups, imgs_all, len(df), mean_t, std_t, criterion)
        infer_ms = (time.time() - t_inf0) * 1000.0
        te_probs_full = probs_map[te_mask]

    tr_ev_loss, tr_ev_acc, tr_ev_mf1, _, _, _ = _eval_group_split(model, tr_groups, imgs_all, len(df), mean_t, std_t, criterion)

    return {
        "model": model,
        "trainable_state": best_state,
        "total_params": tot_p,
        "trainable_params": trn_p,
        "best_epoch": best_epoch,
        "train_time_sec": round(train_time, 2),
        "infer_ms": round(infer_ms, 2),
        "final_train_loss": round(tr_ev_loss, 5),
        "final_train_acc": round(tr_ev_acc, 4),
        "final_train_mf1": round(tr_ev_mf1, 4),
        "curves": curves,
        "te_probs": te_probs_full,
    }


def run_hybrid_arch(backbone_type: str, rnn_type: str, arch_label: str, arch_dir_name: str, partial_ft: bool):
    variant = "partial_ft" if partial_ft else "frozen"
    tag = f"{arch_dir_name}_{variant}"
    print(f"\n=== TRAINING {arch_label} [{variant}] ===", flush=True)
    df, imgs_all = load_visual_dataset()

    oof_probs = np.zeros((len(df), 3), dtype=np.float32)
    fold_rows = []
    all_curves = []
    best_epochs = []
    tot_train_time = 0.0
    tot_infer_ms = 0.0
    tot_params = 0
    trn_params = 0

    max_ep = 20 if partial_ft else 25
    pat = 6 if partial_ft else 7

    for fold_idx, test_s in enumerate(SESSIONS, 1):
        val_s = get_internal_val_session(test_s)
        tr_mask = (df["session"].values != test_s) & (df["session"].values != val_s)
        va_mask = df["session"].values == val_s
        te_mask = df["session"].values == test_s

        res = train_hybrid_fold(
            backbone_type=backbone_type,
            rnn_type=rnn_type,
            partial_ft=partial_ft,
            df=df,
            imgs_all=imgs_all,
            tr_mask=tr_mask,
            va_mask=va_mask,
            te_mask=te_mask,
            max_epochs=max_ep,
            patience=pat,
        )
        oof_probs[te_mask] = res["te_probs"]
        best_epochs.append(res["best_epoch"])
        tot_train_time += res["train_time_sec"]
        tot_infer_ms += res["infer_ms"]
        tot_params = res["total_params"]
        trn_params = res["trainable_params"]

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
            f"  Fold {fold_idx}/7 [{test_s:30s} | val={val_s:16s}] "
            f"ep={res['best_epoch']:2d} tr_acc={res['final_train_acc']:.3f} "
            f"te_mf1={te_metrics['Macro_F1']:.3f} te_finF1={te_metrics['Final_F1']:.3f} te_stF1={te_metrics['State_F1']:.3f} "
            f"({res['train_time_sec']}s)",
            flush=True,
        )
        del res
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pooled = evaluate_3cls_full(df, oof_probs)
    pooled_summary = {
        "Arch": arch_label,
        "Dir": arch_dir_name,
        "Variant": variant,
        "Total_Params": tot_params,
        "Trainable_Params": trn_params,
        "Mean_Best_Epoch": round(float(np.mean(best_epochs)), 1),
        "Median_Best_Epoch": int(np.median(best_epochs)),
        "Total_LOSO_Train_Sec": round(tot_train_time, 2),
        "Total_Test_Infer_Ms": round(tot_infer_ms, 2),
        "Infer_Ms_Per_Frame": round(tot_infer_ms / len(df), 3),
        "Mean_Train_Acc": round(float(np.mean([r["train_acc"] for r in fold_rows])), 4),
        "Mean_Train_Loss": round(float(np.mean([r["train_loss"] for r in fold_rows])), 4),
        **pooled,
    }
    print(
        f"-> POOLED LOSO [{tag}]: Acc={pooled['Acc_3cls']:.4f} MacroF1={pooled['Macro_F1']:.4f} "
        f"StateF1={pooled['State_F1']:.4f} FinalF1={pooled['Final_F1']:.4f} BgFPR={pooled['Bg_FPR']:.4f} "
        f"K126_F1={pooled['K126_F1']:.4f} K254_F1={pooled['K254_F1']:.4f}",
        flush=True,
    )

    ui_epochs = max(6, int(np.median(best_epochs)))
    all_mask = np.ones(len(df), dtype=bool)
    ui_res = train_hybrid_fold(
        backbone_type=backbone_type,
        rnn_type=rnn_type,
        partial_ft=partial_ft,
        df=df,
        imgs_all=imgs_all,
        tr_mask=all_mask,
        va_mask=None,
        te_mask=all_mask,
        fixed_epochs=ui_epochs,
    )

    arch_dir = MODELS_ROOT / arch_dir_name
    ckpt_file = arch_dir / f"{tag}_ui.pt"
    torch.save(
        {
            "arch_label": arch_label,
            "arch_type": backbone_type,
            "temporal_type": rnn_type.lower(),
            "partial_ft": partial_ft,
            "hidden_dim": 32,
            "trainable_state_dict": ui_res["trainable_state"],
            "total_params": tot_params,
            "trainable_params": trn_params,
            "epochs_trained": ui_epochs,
            "class_names": ["Background", "State", "Final"],
            "mean": IMAGENET_MEAN if backbone_type == "cnn" else VIT_MEAN,
            "std": IMAGENET_STD if backbone_type == "cnn" else VIT_STD,
            "backbone_id": "resnet18" if backbone_type == "cnn" else "google/vit-base-patch16-224",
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
    pd.DataFrame(per_session_breakdown(df, oof_probs, arch_label, variant)).to_csv(arch_dir / f"loso_{tag}_sessions.csv", index=False)

    cfg_meta = {
        "arch_label": arch_label,
        "variant": variant,
        "ui_checkpoint": str(ckpt_file.relative_to(ROOT)),
        "pooled_loso_summary": pooled_summary,
        "ui_full_train_acc": ui_res["final_train_acc"],
        "ui_full_train_mf1": ui_res["final_train_mf1"],
        "ui_epochs": ui_epochs,
    }
    (arch_dir / f"{tag}_eval.json").write_text(json.dumps(cfg_meta, indent=2), encoding="utf-8")
    del ui_res
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pooled_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["cnn_hybrids", "vit_hybrids", "all"], default="all")
    args = parser.parse_args()

    configs = []
    if args.group in ("cnn_hybrids", "all"):
        configs.extend([
            ("cnn", "GRU", "CNN + GRU (ResNet-18 + BiGRU)", "cnn_gru", False),
            ("cnn", "GRU", "CNN + GRU (ResNet-18 + BiGRU)", "cnn_gru", True),
            ("cnn", "LSTM", "CNN + LSTM (ResNet-18 + BiLSTM)", "cnn_lstm", False),
            ("cnn", "LSTM", "CNN + LSTM (ResNet-18 + BiLSTM)", "cnn_lstm", True),
        ])
    if args.group in ("vit_hybrids", "all"):
        configs.extend([
            ("vit", "GRU", "ViT + GRU (ViT-B/16 + BiGRU)", "vit_gru", False),
            ("vit", "GRU", "ViT + GRU (ViT-B/16 + BiGRU)", "vit_gru", True),
            ("vit", "LSTM", "ViT + LSTM (ViT-B/16 + BiLSTM)", "vit_lstm", False),
            ("vit", "LSTM", "ViT + LSTM (ViT-B/16 + BiLSTM)", "vit_lstm", True),
        ])

    summaries = []
    for bb, rtype, lbl, dname, pft in configs:
        s = run_hybrid_arch(bb, rtype, lbl, dname, pft)
        summaries.append(s)

    out_csv = VISUAL_RESULTS_DIR / f"hybrid_{args.group}_loso_summary.csv"
    pd.DataFrame(summaries).to_csv(out_csv, index=False)
    print(f"\nSaved hybrid [{args.group}] results to {out_csv}", flush=True)


if __name__ == "__main__":
    main()

