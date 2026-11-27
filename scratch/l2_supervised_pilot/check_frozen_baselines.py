import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import sys

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
sys.path.insert(0, str(ROOT))

from modules.l2.keyframe_selector import KeyframeSelectorL2_2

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

def main():
    # Load sessions once
    sess_data = {}
    all_gt_uids = set()
    gt_role_map = {}
    for s in SESSIONS:
        l2 = ROOT / "sessions" / s / "level2"
        fc = json.loads((l2 / "features_cache.json").read_text(encoding="utf-8"))
        gr = json.loads((l2 / "grouping_runs.json").read_text(encoding="utf-8"))
        qc = json.loads((l2 / "quality_cache.json").read_text(encoding="utf-8"))
        vit = dict(np.load(l2 / "vit_embeddings.npz"))
        gt_df = pd.read_csv(l2 / "l2_2_ground_truth.csv")
        role_col = "role_type" if "role_type" in gt_df.columns else "role"
        for _, row in gt_df.iterrows():
            uid = f"{s}/{row['frame_filename']}"
            all_gt_uids.add(uid)
            gt_role_map[uid] = str(row[role_col])
        q_map = {fn: float(info["quality_score"]) for fn, info in qc.get("frames", qc).items()}
        t_map = {(t["frame_a"], t["frame_b"]): t for t in fc["transitions"]}
        sess_data[s] = {
            "groups": gr["approach_a2"]["groups"],
            "vit": vit,
            "t_map": t_map,
            "q_map": q_map,
        }

    modes = ["A", "B", "C", "D", "E1", "E2", "F"]
    rows = []
    for m in modes:
        sel_uids = set()
        for s in SESSIONS:
            sd = sess_data[s]
            res = KeyframeSelectorL2_2.run_all_groups(
                groups=sd["groups"],
                mode=m,
                vit_embeddings=sd["vit"],
                cached_transitions_map=sd["t_map"],
                quality_map=sd["q_map"],
            )
            for g_res in res:
                for fn in g_res["selected_filenames"]:
                    sel_uids.add(f"{s}/{fn}")

        tp = len(sel_uids & all_gt_uids)
        k = len(sel_uids)
        fp = k - tp
        fn_cnt = len(all_gt_uids) - tp
        prec = tp / k if k else 0.0
        rec = tp / len(all_gt_uids)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        final_tp = sum(1 for u in sel_uids if gt_role_map.get(u) == "final")
        state_tp = sum(1 for u in sel_uids if gt_role_map.get(u) == "state")

        dom_stats = {}
        for dom in ["Slides", "LinAlg_Matrix", "Math", "Coding"]:
            dom_s = [s for s, d in DOMAIN_MAP.items() if d == dom]
            d_gt = {u for u in all_gt_uids if u.split("/")[0] in dom_s}
            d_sel = {u for u in sel_uids if u.split("/")[0] in dom_s}
            d_tp = len(d_gt & d_sel)
            dp = d_tp / len(d_sel) if d_sel else 0.0
            dr = d_tp / len(d_gt) if d_gt else 0.0
            df1 = 2 * dp * dr / (dp + dr) if (dp + dr) else 0.0
            dom_stats[f"{dom}_K"] = len(d_sel)
            dom_stats[f"{dom}_TP"] = d_tp
            dom_stats[f"{dom}_F1"] = round(df1, 4)

        row = {
            "Mode": m,
            "Selected_K": k,
            "TP": tp,
            "FP": fp,
            "FN": fn_cnt,
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "Final_Rec": round(final_tp / 70, 4),
            "State_Rec": round(state_tp / 56, 4),
            **dom_stats,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = ROOT / "scratch" / "l2_supervised_pilot" / "frozen_l2_2_baselines.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()

