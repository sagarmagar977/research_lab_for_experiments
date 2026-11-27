import json
import os
from pathlib import Path
import pandas as pd
import torch
import sys

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
sys.path.insert(0, str(ROOT))

if "HF_HOME" in os.environ:
    _drive = os.path.splitdrive(os.environ["HF_HOME"])[0]
    if _drive and not os.path.exists(_drive + "\\"):
        os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")

from modules.l2.quality_cache import resolve_candidate_image_dir

def main():
    for d in ["models", "L1_models", "scratch/l2_supervised_pilot"]:
        p = ROOT / d
        print(f"=== {d} ===")
        if p.exists():
            for sub in sorted(p.rglob("*")):
                if len(sub.relative_to(ROOT).parts) <= 4:
                    print(" ", sub.relative_to(ROOT))

    for name, cp in [
        ("HF_HOME", Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))),
        ("TORCH_HOME", Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch"))),
    ]:
        print(f"=== {name}: {cp} (exists={cp.exists()}) ===")
        if cp.exists():
            big = [x for x in cp.rglob("*") if x.is_file() and x.stat().st_size > 1_000_000]
            for b in sorted(big)[:15]:
                print(f"  {b} ({b.stat().st_size / 1e6:.1f} MB)")

    for mod in ["torchvision", "transformers", "timm", "PIL", "cv2"]:
        try:
            m = __import__(mod)
            print(f"lib {mod}: {getattr(m, '__version__', 'ok')}")
        except Exception as e:
            print(f"lib {mod}: MISSING ({e})")

    print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

    df = pd.read_csv(ROOT / "scratch/l2_supervised_pilot/pilot_dataset.csv")
    missing_imgs = 0
    for s, gdf in df.groupby("session"):
        cdir = resolve_candidate_image_dir(str(ROOT / "sessions" / s))
        miss = sum(1 for fn in gdf["filename"] if not (Path(cdir) / fn).exists())
        missing_imgs += miss
        print(f"Session {s}: dir={cdir}, n={len(gdf)}, missing={miss}")

    cdir_st = resolve_candidate_image_dir(str(ROOT / "sessions" / "streamlit-session"))
    fc_st = json.loads((ROOT / "sessions" / "streamlit-session" / "level2" / "features_cache.json").read_text(encoding="utf-8"))
    miss_st = sum(1 for f in fc_st["frames"] if not (Path(cdir_st) / f["filename"]).exists())
    print(f"Unseen streamlit-session: dir={cdir_st}, n={len(fc_st['frames'])}, missing={miss_st}")
    print("TOTAL MISSING GT IMAGES:", missing_imgs)

if __name__ == "__main__":
    main()

