import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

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
    balanced_class_weights,
    count_model_params,
    evaluate_3cls_full,
    get_internal_val_session,
    load_visual_dataset,
    per_session_breakdown,
    prepare_batch_tensors,
    set_seed,
)


def _eval_frame_split(
    model: FrameVisualClassifier,
    imgs_uint8: torch.Tensor,
    y3: np.ndarray,
    mean_t,
    std_t,
    criterion: nn.Module,
    batch_size: int = 64,
) -> Tuple[float, float, float, float, np.ndarray]:
    model.eval()
    all_logits = []
    t_loss = 0.0
    n_tot = len(y3)
    y_t_all = torch.tensor(y3, dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        for i in range(0, n_tot, batch_size):
            xb = prepare_batch_tensors(imgs_uint8[i : i + batch_size], mean_t, std_t, augment=False)
            yb = y_t_all[i : i + batch_size]
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits.float(), yb)
            t_loss += float(loss.item()) * len(yb)
            all_logits.append(logits.float().cpu())
    logits_cat = torch.cat(all_logits, dim=0)
    probs = torch.softmax(logits_cat, dim=-1).numpy()
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y3, preds))
    mf1 = float(f1_score(y3, preds, labels=[0, 1, 2], average="macro", zero_division=0))
    y_bin = (y3 > 0).astype(int)
    kf_s = probs[:, 1] + probs[:, 2]
    roc = float(roc_auc_score(y_bin, kf_s)) if len(np.unique(y_bin)) > 1 else 0.5
    return t_loss / max(1, n_tot), acc, mf1, roc, probs


def train_single_frame_fold(
    backbone_type: str,
    partial_ft: bool,
    df: pd.DataFrame,
    imgs_all: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray | None,
    te_idx: np.ndarray | None,
    max_epochs: int = 25,
    patience: int = 7,
    fixed_epochs: int | None = None,
) -> Dict:
    set_seed(SEED)
    mean_t, std_t = (IMAGENET_MEAN, IMAGENET_STD) if backbone_type == "cnn" else (VIT_MEAN, VIT_STD)
    model = FrameVisualClassifier(backbone_type=backbone_type, partial_ft=partial_ft, dropout=0.30).to(DEVICE)

    # Assert trainable_state_dict matches requires_grad params cleanly
    grad_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    saved_param_keys = {k for k in model.trainable_state_dict().keys() if k in dict(model.named_parameters())}
    assert grad_keys == saved_param_keys, f"Trainable dict mismatch! diff={grad_keys ^ saved_param_keys}"

    y_tr = df["y_3cls"].values[tr_idx].astype(np.int64)
    w_cls = balanced_class_weights(y_tr)
    criterion = nn.CrossEntropyLoss(weight=w_cls, label_smoothing=0.05)

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head.")]
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head.")]
    param_groups = [{"params": head_params, "lr": 1e-3, "weight_decay": 1e-2}]
    if bb_params:
        bb_lr = 5e-5 if backbone_type == "cnn" else 2e-5
        param_groups.append({"params": bb_params, "lr": bb_lr, "weight_decay": 1e-2})

    epochs_run = fixed_epochs if fixed_epochs is not None else max_epochs
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs_run), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    tr_ds = TensorDataset(imgs_all[tr_idx], torch.tensor(y_tr, dtype=torch.long))
    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True, drop_last=False)

    best_score = -1e9
    best_epoch = 1
    best_state = None
    no_imp = 0
    curves = []

    t0 = time.time()
    for ep in range(1, epochs_run + 1):
        model.train()
        ep_loss = 0.0
        ep_correct = 0
        ep_n = 0
        for bx_u8, by in tr_loader:
            bx = prepare_batch_tensors(bx_u8, mean_t, std_t, augment=True, clip_consistent=False)
            by_dev = by.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(bx)
                loss = criterion(logits.float(), by_dev)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.item()) * len(by_dev)
            ep_correct += int((logits.argmax(dim=-1) == by_dev).sum().item())
            ep_n += len(by_dev)
        scheduler.step()

        tr_loss = ep_loss / max(1, ep_n)
        tr_acc = ep_correct / max(1, ep_n)

        if va_idx is not None:
            y_va = df["y_3cls"].values[va_idx].astype(np.int64)
            va_loss, va_acc, va_mf1, va_roc, _ = _eval_frame_split(model, imgs_all[va_idx], y_va, mean_t, std_t, criterion)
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
    te_probs = None
    infer_ms = 0.0
    if te_idx is not None:
        y_te = df["y_3cls"].values[te_idx].astype(np.int64)
        t_inf0 = time.time()
        _, _, _, _, te_probs = _eval_frame_split(model, imgs_all[te_idx], y_te, mean_t, std_t, criterion)
        infer_ms = (time.time() - t_inf0) * 1000.0

    tr_ev_loss, tr_ev_acc, tr_ev_mf1, _, _ = _eval_frame_split(model, imgs_all[tr_idx], y_tr, mean_t, std_t, criterion)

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
        "te_probs": te_probs,
    }


def run_architecture(backbone_type: str, arch_label: str, arch_dir_name: str, partial_ft: bool):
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

    for fold_idx, test_s in enumerate(SESSIONS, 1):
        val_s = get_internal_val_session(test_s)
        tr_idx = np.where((df["session"].values != test_s) & (df["session"].values != val_s))[0]
        va_idx = np.where(df["session"].values == val_s)[0]
        te_idx = np.where(df["session"].values == test_s)[0]

        res = train_single_frame_fold(
            backbone_type=backbone_type,
            partial_ft=partial_ft,
            df=df,
            imgs_all=imgs_all,
            tr_idx=tr_idx,
            va_idx=va_idx,
            te_idx=te_idx,
            max_epochs=25,
            patience=7,
        )
        oof_probs[te_idx] = res["te_probs"]
        best_epochs.append(res["best_epoch"])
        tot_train_time += res["train_time_sec"]
        tot_infer_ms += res["infer_ms"]
        tot_params = res["total_params"]
        trn_params = res["trainable_params"]

        for c in res["curves"]:
            c["fold_test_session"] = test_s
            c["fold_val_session"] = val_s
            all_curves.append(c)

        te_metrics = evaluate_3cls_full(df.iloc[te_idx], res["te_probs"])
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
        # Clean GPU memory between folds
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

    # Train full-7-session UI checkpoint matching median LOSO epoch
    ui_epochs = max(6, int(np.median(best_epochs)))
    all_idx = np.arange(len(df))
    ui_res = train_single_frame_fold(
        backbone_type=backbone_type,
        partial_ft=partial_ft,
        df=df,
        imgs_all=imgs_all,
        tr_idx=all_idx,
        va_idx=None,
        te_idx=all_idx,
        fixed_epochs=ui_epochs,
    )

    arch_dir = MODELS_ROOT / arch_dir_name
    ckpt_file = arch_dir / f"{tag}_ui.pt"
    torch.save(
        {
            "arch_label": arch_label,
            "arch_type": backbone_type,
            "temporal_type": "none",
            "partial_ft": partial_ft,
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
    summaries = []
    for bb, lbl, dname in [("cnn", "CNN (ResNet-18)", "cnn"), ("vit", "ViT (ViT-B/16)", "vit")]:
        for pft in [False, True]:
            s = run_architecture(bb, lbl, dname, pft)
            summaries.append(s)
    out_csv = VISUAL_RESULTS_DIR / "standalone_loso_summary.csv"
    pd.DataFrame(summaries).to_csv(out_csv, index=False)
    print(f"\nSaved standalone results to {out_csv}", flush=True)


if __name__ == "__main__":
    main()

