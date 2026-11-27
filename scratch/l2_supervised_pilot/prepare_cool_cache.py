import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as tv_models

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
torch.set_num_threads(2)

import sys
ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
PILOT_DIR = ROOT / "scratch" / "l2_supervised_pilot"
sys.path.insert(0, str(PILOT_DIR))

from visual_common import (
    DEVICE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    VIT_MEAN,
    VIT_STD,
    VISUAL_RESULTS_DIR,
    load_visual_dataset,
    prepare_batch_tensors,
    set_seed,
)
from transformers import ViTModel


def main():
    set_seed(42)
    _, imgs_all = load_visual_dataset()
    N = imgs_all.size(0)
    print(f"Preparing low-power cooled feature caches for N={N} frames on {DEVICE}...", flush=True)

    # 1. Exact split parity check for ViT-B/16 (transformers 5.17: embeddings + layers[0..10] -> layers[11] + layernorm)
    vit = ViTModel.from_pretrained("google/vit-base-patch16-224", add_pooling_layer=False, local_files_only=True).to(DEVICE).eval()
    rn = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1).to(DEVICE).eval()

    x_test_u8 = imgs_all[:4]
    with torch.no_grad():
        xv = prepare_batch_tensors(x_test_u8, VIT_MEAN, VIT_STD, augment=False)
        vit_full = vit(pixel_values=xv).last_hidden_state[:, 0]
        h = vit.embeddings(xv)
        for blk in vit.layers[:-1]:
            h = blk(h)
            if isinstance(h, tuple):
                h = h[0]
        h_last = vit.layers[-1](h)
        if isinstance(h_last, tuple):
            h_last = h_last[0]
        vit_split = vit.layernorm(h_last)[:, 0]
        vit_diff = float((vit_full - vit_split).abs().max().item())
        print(f"[PARITY CHECK] ViT full vs split max abs diff = {vit_diff:.2e}", flush=True)
        assert vit_diff < 1e-4, f"ViT split mismatch: {vit_diff}"

        xr = prepare_batch_tensors(x_test_u8, IMAGENET_MEAN, IMAGENET_STD, augment=False)
        h3 = rn.layer3(rn.layer2(rn.layer1(rn.maxpool(rn.relu(rn.bn1(rn.conv1(xr)))))))
        rn_split = rn.avgpool(rn.layer4(h3)).flatten(1)
        rn.fc = torch.nn.Identity()
        rn_full = rn(xr)
        rn_diff = float((rn_full - rn_split).abs().max().item())
        print(f"[PARITY CHECK] ResNet-18 full vs split max abs diff = {rn_diff:.2e}", flush=True)
        assert rn_diff < 1e-5, f"ResNet split mismatch: {rn_diff}"

    # 2. Compute ViT views (Clean + 2 Augs -> h10_views [3, N, 197, 768] + cls_views [4, N, 768])
    vit_out = VISUAL_RESULTS_DIR / "vit_cool_cache.pt"
    if not vit_out.exists():
        t0 = time.time()
        cls_views = []
        h10_views = []
        n_views = 4
        for v in range(n_views):
            aug = (v > 0)
            v_cls = []
            v_h10 = []
            with torch.no_grad():
                for i in range(0, N, 16):
                    xb = prepare_batch_tensors(imgs_all[i : i + 16], VIT_MEAN, VIT_STD, augment=aug, clip_consistent=False)
                    with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                        h = vit.embeddings(xb)
                        for blk in vit.layers[:-1]:
                            h = blk(h)
                            if isinstance(h, tuple):
                                h = h[0]
                        if v < 3:
                            v_h10.append(h.half().cpu())
                        h11 = vit.layers[-1](h)
                        if isinstance(h11, tuple):
                            h11 = h11[0]
                        cls_tok = vit.layernorm(h11)[:, 0]
                        v_cls.append(cls_tok.half().cpu())
                    time.sleep(0.03)  # Gentle GPU cooling gap
            cls_views.append(torch.cat(v_cls, dim=0))
            if v < 3:
                h10_views.append(torch.cat(v_h10, dim=0))
            print(f"  ViT view {v+1}/{n_views} cached ({time.time()-t0:.1f}s)", flush=True)
            time.sleep(1.5)
        torch.save({"cls_views": torch.stack(cls_views, dim=0), "h10_views": torch.stack(h10_views, dim=0)}, vit_out)
        print(f"Saved {vit_out.name} in {time.time()-t0:.1f}s", flush=True)
    del vit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(2.0)

    # 3. Compute CNN views (Clean + 2 Augs -> h3_views [3, N, 256, 14, 14] + vec_views [4, N, 512])
    cnn_out = VISUAL_RESULTS_DIR / "cnn_cool_cache.pt"
    if not cnn_out.exists():
        t0 = time.time()
        vec_views = []
        h3_views = []
        n_views = 4
        for v in range(n_views):
            aug = (v > 0)
            v_vec = []
            v_h3 = []
            with torch.no_grad():
                for i in range(0, N, 32):
                    xb = prepare_batch_tensors(imgs_all[i : i + 32], IMAGENET_MEAN, IMAGENET_STD, augment=aug, clip_consistent=False)
                    with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                        h3 = rn.layer3(rn.layer2(rn.layer1(rn.maxpool(rn.relu(rn.bn1(rn.conv1(xb)))))))
                        if v < 3:
                            v_h3.append(h3.half().cpu())
                        vec = rn.avgpool(rn.layer4(h3)).flatten(1)
                        v_vec.append(vec.half().cpu())
                    time.sleep(0.02)
            vec_views.append(torch.cat(v_vec, dim=0))
            if v < 3:
                h3_views.append(torch.cat(v_h3, dim=0))
            print(f"  CNN view {v+1}/{n_views} cached ({time.time()-t0:.1f}s)", flush=True)
            time.sleep(1.0)
        torch.save({"vec_views": torch.stack(vec_views, dim=0), "h3_views": torch.stack(h3_views, dim=0)}, cnn_out)
        print(f"Saved {cnn_out.name} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
