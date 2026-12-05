import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.l2.ungrouped_loader import list_l1_candidate_sessions, load_ungrouped_candidate_frames
from modules.l2_ungrouped_curator import (
    load_ungrouped_curation_meta,
    load_ungrouped_ground_truth,
    save_ungrouped_ground_truth,
)


class TestUngroupedLevel2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.sessions_root = os.path.join(self.tmp.name, "sessions")
        os.makedirs(self.sessions_root, exist_ok=True)

        # Session A: no grouping_runs.json, timestamps in filenames
        self.sess_a = os.path.join(self.sessions_root, "session_a")
        cand_a = os.path.join(self.sess_a, "v3_candidate_frames")
        os.makedirs(cand_a, exist_ok=True)
        for fname in ["frame_03_t30.0s.jpg", "frame_01_t5.0s.jpg", "frame_02_t15.5s.jpg"]:
            with open(os.path.join(cand_a, fname), "wb") as f:
                f.write(b"\xff\xd8\xff\xe0")

        # Session B: independent session
        self.sess_b = os.path.join(self.sessions_root, "session_b")
        cand_b = os.path.join(self.sess_b, "selected_frames")
        os.makedirs(cand_b, exist_ok=True)
        for fname in ["img_10.png", "img_2.png"]:
            with open(os.path.join(cand_b, fname), "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_runs_without_grouping_runs_json(self):
        sessions = list_l1_candidate_sessions(self.sessions_root)
        self.assertEqual(sessions, ["session_a", "session_b"])
        self.assertFalse(os.path.exists(os.path.join(self.sess_a, "level2", "grouping_runs.json")))

    def test_chronological_order_and_null_group_id(self):
        frames_a = load_ungrouped_candidate_frames(self.sess_a, session_id="session_a")
        self.assertEqual(
            [f["frame_filename"] for f in frames_a],
            ["frame_01_t5.0s.jpg", "frame_02_t15.5s.jpg", "frame_03_t30.0s.jpg"],
        )
        self.assertEqual([f["chronological_idx"] for f in frames_a], [0, 1, 2])
        self.assertTrue(all(f["group_id"] is None for f in frames_a))
        self.assertTrue(all(f["session_id"] == "session_a" for f in frames_a))

        frames_b = load_ungrouped_candidate_frames(self.sess_b, session_id="session_b")
        self.assertEqual([f["frame_filename"] for f in frames_b], ["img_2.png", "img_10.png"])

    def test_no_grouping_engine_dependency(self):
        import modules.l2.ungrouped_loader as ul
        import modules.l2_ungrouped_curator as uc

        self.assertNotIn("GroupingEngine", dir(ul))
        self.assertNotIn("GroupingEngine", dir(uc))

    def test_partial_curation_and_three_classes_persist(self):
        frames_a = load_ungrouped_candidate_frames(self.sess_a, session_id="session_a")
        gt_map = {
            "frame_01_t5.0s.jpg": {"role_type": "state", "is_keyframe": 1},
            "frame_03_t30.0s.jpg": {"role_type": "final", "is_keyframe": 1},
        }
        # frame_02_t15.5s.jpg is intentionally unannotated
        save_ungrouped_ground_truth(
            self.sess_a,
            "session_a",
            frames_a,
            gt_map,
            domain_type="Coding demonstrations",
            is_fully_reviewed=False,
        )

        loaded = load_ungrouped_ground_truth(self.sess_a)
        self.assertEqual(loaded["frame_01_t5.0s.jpg"]["role_type"], "state")
        self.assertEqual(loaded["frame_03_t30.0s.jpg"]["role_type"], "final")
        self.assertNotIn("frame_02_t15.5s.jpg", loaded)

        meta = load_ungrouped_curation_meta(self.sess_a)
        self.assertFalse(meta["is_fully_reviewed"])
        self.assertEqual(meta["domain_type"], "Coding demonstrations")

    def test_no_cropping_fallback_or_active_refs(self):
        from modules.l2.quality_cache import resolve_candidate_image_dir

        crop_only = os.path.join(self.sessions_root, "crop_only_sess")
        os.makedirs(os.path.join(crop_only, "v3_crops"), exist_ok=True)
        with open(os.path.join(crop_only, "v3_crops", "c1.jpg"), "wb") as f:
            f.write(b"\xff\xd8\xff\xe0")

        with self.assertRaises(FileNotFoundError):
            resolve_candidate_image_dir(crop_only)
        self.assertEqual(load_ungrouped_candidate_frames(crop_only), [])
        self.assertNotIn("crop_only_sess", list_l1_candidate_sessions(self.sessions_root))

        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(root, "app.py"), "r", encoding="utf-8") as f:
            app_src = f.read()
        for forbidden in ("single_cropper", "batch_manager", "load_detection_engines", "Single Frame Cropper", "Batch Crop Manager"):
            self.assertNotIn(forbidden, app_src)

        with open(os.path.join(root, "modules", "l1_inference.py"), "r", encoding="utf-8") as f:
            l1_src = f.read()
        self.assertNotIn("v3_crops", l1_src)
        self.assertNotIn("v4_crops", l1_src)


if __name__ == "__main__":
    unittest.main()

