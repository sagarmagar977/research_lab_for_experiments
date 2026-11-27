import json
import csv
import math
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

ROOT = Path(r"f:\THESIS\prototype for thesis\candidate frame selction lab")
SESSIONS = [
    "slides_AA",
    "linear_algebra_session",
    "matrix-sesson",
    "MATH-SESSION",
    "math_test_frames",
    "CODING_SESSION",
    "coding_test_frames_l1_curated",
]

def main():
    tot_fc_frames = 0
    tot_a2_frames = 0
    tot_groups = 0
    tot_gt_rows = 0
    all_global_fns = []

    print("=== 1. SCHEMA & COUNTS PER SESSION ===")
    for idx_s, s in enumerate(SESSIONS):
        l2 = ROOT / "sessions" / s / "level2"
        fc = json.loads((l2 / "features_cache.json").read_text(encoding="utf-8"))
        gr = json.loads((l2 / "grouping_runs.json").read_text(encoding="utf-8"))
        qc = json.loads((l2 / "quality_cache.json").read_text(encoding="utf-8"))
        vit = np.load(l2 / "vit_embeddings.npz")
        gt_df = pd.read_csv(l2 / "l2_2_ground_truth.csv")
        pw_df = pd.read_csv(l2 / "l2_pairwise_features.csv")

        if idx_s == 0:
            print("features_cache top keys:", list(fc.keys()))
            print("fc['frames'][0] keys:", list(fc["frames"][0].keys()))
            print("fc['frames'][0] sample types:", {k: type(v).__name__ for k, v in fc["frames"][0].items()})
            print("fc['transitions'][0] keys:", list(fc["transitions"][0].keys()))
            print("grouping_runs top keys:", list(gr.keys()))
            print("approach_a2 keys:", list(gr["approach_a2"].keys()))
            print("approach_a2 group0 keys:", list(gr["approach_a2"]["groups"][0].keys()))
            print("approach_a2 group0 frame0 keys:", list(gr["approach_a2"]["groups"][0]["frames"][0].keys()))
            print("quality_cache top keys:", list(qc.keys()))
            first_q_k = next(iter(qc["frames"].keys())) if "frames" in qc else next(iter(qc.keys()))
            first_q_v = qc["frames"][first_q_k] if "frames" in qc else qc[first_q_k]
            print("quality_cache item sample:", first_q_k, first_q_v)
            print("gt columns:", list(gt_df.columns))
            print("pw columns:", list(pw_df.columns), "rows:", len(pw_df))

        fc_frames = fc["frames"]
        fc_fns = [f["filename"] for f in fc_frames]
        a2_groups = gr["approach_a2"]["groups"]
        a2_fns = []
        for g in a2_groups:
            for f in g["frames"]:
                a2_fns.append(f["filename"])
                all_global_fns.append((s, f["filename"]))

        qc_frames = qc.get("frames", qc)
        vit_keys = set(vit.files)

        tot_fc_frames += len(fc_frames)
        tot_a2_frames += len(a2_fns)
        tot_groups += len(a2_groups)
        tot_gt_rows += len(gt_df)

        # Check duplicates within session
        dup_fc = len(fc_fns) - len(set(fc_fns))
        dup_a2 = len(a2_fns) - len(set(a2_fns))
        dup_gt = len(gt_df) - gt_df["frame_filename"].nunique()

        # Check GT mapping to fc and A2
        a2_set = set(a2_fns)
        fc_set = set(fc_fns)
        gt_fns = set(gt_df["frame_filename"])
        missing_gt_in_a2 = gt_fns - a2_set
        missing_gt_in_fc = gt_fns - fc_set
        missing_vit = a2_set - vit_keys
        missing_qc = a2_set - set(qc_frames.keys())

        # Check chronological order in fc, within groups, and across groups
        fc_ts = [float(f["timestamp_sec"]) for f in fc_frames]
        fc_sorted_ts = fc_ts == sorted(fc_ts)
        fc_sorted_fn = fc_fns == sorted(fc_fns)

        role_col = "role_type" if "role_type" in gt_df.columns else "role"
        # Check whether gt group_id matches A2 group_id
        fn_to_a2_gid = {}
        grp_chrono_ok = True
        grp_fn_sorted_ok = True
        prev_g_last_ts = -1e18
        cross_grp_chrono_ok = True
        for g in a2_groups:
            gid = g["group_id"]
            gts = [float(f["timestamp_sec"]) for f in g["frames"]]
            gfns = [f["filename"] for f in g["frames"]]
            for fn in gfns:
                fn_to_a2_gid[fn] = gid
            if gts != sorted(gts):
                grp_chrono_ok = False
            if gfns != sorted(gfns):
                grp_fn_sorted_ok = False
            if gts and gts[0] < prev_g_last_ts - 1e-6:
                cross_grp_chrono_ok = False
            if gts:
                prev_g_last_ts = gts[-1]

        gid_mismatches = 0
        for _, row in gt_df.iterrows():
            if int(row["group_id"]) != int(fn_to_a2_gid.get(row["frame_filename"], -999)):
                gid_mismatches += 1

        role_counts = dict(Counter(gt_df[role_col].astype(str)))
        is_kf_vals = dict(Counter(gt_df["is_keyframe"].astype(str)))
        print(
            f"{s}: fc={len(fc_frames)} a2={len(a2_fns)} groups={len(a2_groups)} "
            f"gt={len(gt_df)} {role_counts} kf_col={is_kf_vals} | dup(fc={dup_fc},a2={dup_a2},gt={dup_gt}) "
            f"| miss(gt_a2={len(missing_gt_in_a2)},vit={len(missing_vit)},qc={len(missing_qc)},gid_mis={gid_mismatches}) "
            f"| chrono(fc={fc_sorted_ts},grp={grp_chrono_ok},cross={cross_grp_chrono_ok},fn={grp_fn_sorted_ok})"
        )

    print(f"TOTALS: fc={tot_fc_frames}, a2={tot_a2_frames}, groups={tot_groups}, gt={tot_gt_rows}")
    print("Global duplicate filenames across sessions:", len(all_global_fns) - len(set(all_global_fns)))
    fn_only_counter = Counter(fn for _, fn in all_global_fns)
    print("Duplicate filenames ignoring session name:", sum(1 for k, v in fn_only_counter.items() if v > 1))

    print("\n=== 2. MISSING VALUES, RANGES, LEAKAGE & GROUP ANOMALIES ===")
    fc_scalar_vals = {}
    tr_scalar_vals = {}
    q_vals = []
    vit_norms = []
    vit_nan = 0
    missing_prev_trans = 0
    missing_next_trans = 0
    anomalies = []
    total_checked_frames = 0

    for s in SESSIONS:
        l2 = ROOT / "sessions" / s / "level2"
        fc = json.loads((l2 / "features_cache.json").read_text(encoding="utf-8"))
        gr = json.loads((l2 / "grouping_runs.json").read_text(encoding="utf-8"))
        qc = json.loads((l2 / "quality_cache.json").read_text(encoding="utf-8"))
        vit = np.load(l2 / "vit_embeddings.npz")
        gt_df = pd.read_csv(l2 / "l2_2_ground_truth.csv")
        role_col = "role_type" if "role_type" in gt_df.columns else "role"
        gt_role = dict(zip(gt_df["frame_filename"], gt_df[role_col]))
        qc_frames = qc.get("frames", qc)

        trans_map = {(t["frame_a"], t["frame_b"]): t for t in fc["transitions"]}
        fc_ordered = [f["filename"] for f in fc["frames"]]

        # Check all consecutive transitions in fc
        for i in range(len(fc_ordered) - 1):
            if (fc_ordered[i], fc_ordered[i + 1]) not in trans_map:
                missing_next_trans += 1

        for f in fc["frames"]:
            total_checked_frames += 1
            fn = f["filename"]
            for k, v in f.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    fc_scalar_vals.setdefault(k, []).append(float(v))
            q_info = qc_frames.get(fn)
            if isinstance(q_info, dict):
                q_vals.append(float(q_info.get("quality_score", float("nan"))))
            v = vit[fn]
            if np.isnan(v).any() or np.isinf(v).any():
                vit_nan += 1
            vit_norms.append(float(np.linalg.norm(v)))

        for t in fc["transitions"]:
            for k, v in t.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    tr_scalar_vals.setdefault(k, []).append(float(v))

        for g in gr["approach_a2"]["groups"]:
            gid = g["group_id"]
            g_fns = [f["filename"] for f in g["frames"]]
            roles = [gt_role.get(fn, "none") for fn in g_fns]
            n_f = sum(1 for r in roles if r == "final")
            n_s = sum(1 for r in roles if r == "state")
            final_idxs = [i for i, r in enumerate(roles) if r == "final"]
            if n_f != 1 or (final_idxs and final_idxs[-1] != len(g_fns) - 1):
                anomalies.append((s, gid, len(g_fns), n_f, n_s, final_idxs))

    print("fc numeric fields stats:")
    for k, vals in fc_scalar_vals.items():
        arr = np.array(vals, dtype=float)
        nans = int(np.isnan(arr).sum() + np.isinf(arr).sum())
        print(f"  {k}: n={len(arr)}, nan_inf={nans}, min={np.nanmin(arr):.4f}, max={np.nanmax(arr):.4f}, mean={np.nanmean(arr):.4f}, std={np.nanstd(arr):.4f}")

    print("transition numeric fields stats:")
    for k, vals in tr_scalar_vals.items():
        arr = np.array(vals, dtype=float)
        nans = int(np.isnan(arr).sum() + np.isinf(arr).sum())
        print(f"  {k}: n={len(arr)}, nan_inf={nans}, min={np.nanmin(arr):.4f}, max={np.nanmax(arr):.4f}, mean={np.nanmean(arr):.4f}, std={np.nanstd(arr):.4f}")

    q_arr = np.array(q_vals, dtype=float)
    v_arr = np.array(vit_norms, dtype=float)
    print(f"quality_score: n={len(q_arr)}, nan={int(np.isnan(q_arr).sum())}, min={np.min(q_arr):.4f}, max={np.max(q_arr):.4f}, mean={np.mean(q_arr):.4f}, std={np.std(q_arr):.4f}")
    print(f"vit_embeddings: n={len(v_arr)}, nan_vecs={vit_nan}, norm min={np.min(v_arr):.4f}, max={np.max(v_arr):.4f}, mean={np.mean(v_arr):.4f}")
    print(f"Missing consecutive transition entries in features_cache: {missing_next_trans}")
    print(f"Group GT anomalies (n_final != 1 or final != last_frame) count={len(anomalies)}:")
    for a in anomalies:
        print(" ", a)

if __name__ == "__main__":
    main()
