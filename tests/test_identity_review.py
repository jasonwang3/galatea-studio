"""Offline evidence, score and provenance checks for the portrait veto."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import face_fit
import identity_review as review


class PortraitAudit(unittest.TestCase):
    def vote(self, score=85, **changes):
        data = {
            "scores": dict.fromkeys(review.AXES, score),
            "same_identity": True,
            "blocking": False,
            "front": "正面证据",
            "oblique": "斜面证据",
            "profile": "侧面证据",
            "advice": "保留",
            "adjustments": {},
        }
        data.update(changes)
        return review.grade(data)

    def test_independent_veto_and_required_evidence(self):
        self.assertTrue(self.vote()["approved"])
        self.assertFalse(self.vote(84)["approved"])
        self.assertFalse(self.vote(100, blocking=True)["approved"])
        self.assertFalse(self.vote(100, same_identity=False)["approved"])
        scores = dict.fromkeys(review.AXES, 100)
        scores["角色画风"] = 74
        self.assertFalse(self.vote(scores=scores)["approved"])
        for invalid in [
            {"profile": " "},
            {"scores": {}},
            {"adjustments": {"legs": 1.10}},
            {"scores": dict.fromkeys(review.AXES, True)},
            {"adjustments": {"jaw": 1.8}},
        ]:
            with self.assertRaises(ValueError):
                self.vote(**invalid)

    def test_stale_plate_or_new_measurement_prevents_reuse(self):
        target = {"spacing": 0.37}
        report = {
            "review": self.vote(),
            "target": target,
            "measured": {"spacing": 0.371},
            "panel": "a",
            "approved": True,
        }
        self.assertTrue(review.passed(report, target, "a"))
        self.assertFalse(review.passed(report, target, "b"))
        self.assertFalse(review.passed(report, {"spacing": 0.371}, "a"))
        for measured in ({}, {"spacing": 0.4}, {"spacing": float("nan")}):
            self.assertFalse(
                review.passed(dict(report, measured=measured), target, "a")
            )

    def test_only_selected_white_model_can_supply_landmarks(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            head, shape, record = (
                folder / "final.png",
                folder / "02-shape.png",
                folder / "run.json",
            )
            shape.write_bytes(b"approved")
            event = {
                "i": 0,
                "file": shape.name,
                "hash": sha256(shape.read_bytes()).hexdigest(),
            }
            job = {
                "mode": "full",
                "accepted": {"0": shape.name},
                "events": [event, dict(event, file="03-shape.png")],
            }
            record.write_text(json.dumps(job))
            self.assertEqual(face_fit.bone_sheet(head), shape)
            shape.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                face_fit.bone_sheet(head)
            record.write_text(json.dumps(dict(job, mode="direct")))
            self.assertIsNone(face_fit.bone_sheet(head))

    def test_numeric_repair_targets_only_failing_features(self):
        report = {
            "target": {"iris_w": 0.146, "eye_y": 0.630, "lip_w": 0.117},
            "measured": {"iris_w": 0.122, "eye_y": 0.648, "lip_w": 0.116},
        }
        report["failed"] = face_fit.differences(report["target"], report["measured"])
        edits = review.correction(report)
        self.assertEqual(set(edits), {"iris_width", "eye_level"})
        self.assertGreater(edits["iris_width"], 1)
        self.assertLess(edits["eye_level"], 1)

    def test_identity_view_clips_do_not_count_white_background(self):
        from PIL import Image, ImageDraw

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "identity-pairs.png"
            panel = Image.new("RGB", (1600, 1248), "#ffe2dd")
            draw = ImageDraw.Draw(panel)
            for left in (250, 650):
                draw.rectangle((left, 1052, left + 9, 1127), fill="white")
                draw.rectangle((left + 35, 1074, left + 63, 1112), fill="white")
                draw.rectangle((left + 64, 1066, left + 79, 1118), fill="#309794")
            panel.save(path)
            expected = {"侧面眼白后缘至虹膜前缘": 45, "侧面可见虹膜宽": 16}
            self.assertEqual(face_fit.profile_evidence(path), [expected, expected])
            draw.rectangle((650, 1052, 750, 1127), fill="white")
            panel.save(path)
            self.assertIsNone(face_fit.profile_evidence(path))

    def test_new_controls_remain_bounded(self):
        import model_flow

        for name in ("lash_depth", "profile_span", "lip_relief"):
            self.assertIn(name, review.CONTROLS)
            edited = model_flow.apply_edits({name: 1.12}, {name: 1.26})
            self.assertLessEqual(edited[name], 1 + model_flow.BOUNDS[name] + 1e-8)
