import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import anatomy_review
import static_kernel as kernel


class KernelTests(unittest.TestCase):
    def test_no_general_execution(self):
        for source in (
            "x.__class__",
            "x**2",
            "x/0",
            "open('demo')",
            "x-x",
            "1-x",
            "x",
            "1e200*x",
            "x-" * 1000,
        ):
            with self.assertRaises(ValueError):
                kernel.compile_curve(source)

    def test_restore_requires_same_source(self):
        curve = kernel.compile_curve("x-0.46*x*(1-x)")
        self.assertEqual(len(curve["lut"]), 257)
        self.assertEqual((curve["lut"][0], curve["lut"][-1]), (0, 1))
        item = {
            "code": curve["source"],
            "digest": curve["digest"],
            "state": "回放通过，隔离试用",
            "proof": {"mesh": {}},
        }
        guide = SimpleNamespace()
        kernel.restore(guide, {"kernel": item})
        self.assertEqual(guide.profile_curve, curve["lut"])
        item["code"] = "x-0.45*x*(1-x)"
        with self.assertRaises(ValueError):
            kernel.restore(guide, {"kernel": item})

    def test_failed_trial_quarantined(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "review.json"
            path.write_text(
                json.dumps(
                    {"kernel": {"proof": {"mesh": {}}, "state": "回放通过，隔离试用"}}
                )
            )
            kernel.finish(root, False)
            item = json.loads(path.read_text())
            self.assertIn("回滚", item["kernel"]["state"])
            guide = SimpleNamespace()
            kernel.restore(guide, item)
            self.assertFalse(hasattr(guide, "profile_curve"))

    def test_extremity_context_only_excludes_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "body.png"
            img = Image.new("RGB", (1920, 840))

            def reference():
                img.save(path)
                return anatomy_review.extremity_context(path).read_bytes()

            before = reference()
            img.putpixel((5, 120), (255, 0, 0))
            self.assertEqual(before, reference())
            img.putpixel((34, 597), (255, 0, 0))
            self.assertNotEqual(before, reference())

    def test_one_level_at_boundary_keeps_review_inputs_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "body.png"
            img = Image.new("RGB", (1920, 840), (122, 127, 130))
            img.save(path)
            original = anatomy_review.extremity_context(path).read_bytes()
            img.putpixel((192, 176), (122, 128, 130))
            img.save(path)
            changed = anatomy_review.extremity_context(path)
            self.assertNotEqual(original, changed.read_bytes())
            with Image.open(changed) as saved:
                self.assertEqual(saved.getpixel((192, 0)), (122, 128, 130))
