import json
from pathlib import Path
import tempfile
import unittest

import material_fit as model


class CalibrationTests(unittest.TestCase):
    def test_reference_units_and_provenance(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = model.profile(Path(root))
        self.assertEqual(cfg["custom"], [])
        self.assertIn("猪", cfg["muscle"])
        laws = cfg["laws"]
        self.assertAlmostEqual(laws["bflh"]["kPa"]*.08, 63.7)
        self.assertAlmostEqual(laws["cross"]["kPa"]*.30, .90)
        self.assertAlmostEqual(laws["wale"]["kPa"]*.5824*50*1.13/1000, 6.58)
        self.assertIsNone(laws["course"]["rmseKPa"])

    def test_custom_data_are_local_and_change_digest(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            before = model.profile(folder)
            custom = dict(source="台架试样", fabric=dict(widthMM=50, thicknessMM=1,
                           course=[[.1, .5], [.2, 1]], wale=[[.1, 1], [.2, 2]]))
            path = folder/"material-tests.json"
            path.write_text(json.dumps(custom))
            after = model.profile(folder)
            self.assertNotEqual(before["digest"], after["digest"])
            self.assertEqual(after["muscle"], before["muscle"])
            self.assertEqual(after["custom"], ["fabric"])
            self.assertNotIn("fabric", after["references"])
            self.assertAlmostEqual(after["laws"]["course"]["kPa"], 100)
            self.assertAlmostEqual(after["laws"]["course"]["rmseKPa"], 0)
            custom["fabric"]["widthMM"] = 0
            path.write_text(json.dumps(custom))
            with self.assertRaises(ValueError):
                model.profile(folder)

    def test_malformed_loading_curves_fail_closed(self):
        for data in [[], [[0, 1]], [[.1, float("nan")]], [[.1, 1], [.1, 2]],
                     [[.1, 2], [.2, 1]], [[.1, False]], [[-.01, 20]]]:
            with self.assertRaises(ValueError):
                model.fit(data)
