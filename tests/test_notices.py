"""Check that source notices stay in sync with the pinned components."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTICE = (ROOT / "NOTICE.md").read_text(encoding="utf-8")


class NoticeTests(unittest.TestCase):
    def test_project_and_upstream_licenses(self):
        mit = (ROOT / "LICENSE").read_text(encoding="utf-8")
        copyright_line = "Copyright (c) 2026 Dmitry Gureev"
        self.assertIn("MIT License", mit)
        self.assertIn(copyright_line, mit)
        self.assertIn(copyright_line, NOTICE)
        apache = (ROOT / "licenses/Apache-2.0.txt").read_text(encoding="utf-8")
        self.assertIn("Version 2.0, January 2004", apache)
        self.assertIn("Copyright contributors to the vLLM project", NOTICE)

    def test_patch_notices(self):
        lock = json.loads((ROOT / "engine.lock.json").read_bytes())
        names = [entry["patch"] for entry in lock["files"].values()]
        self.assertCountEqual(
            names, [p.name for p in (ROOT / "patches").glob("*.patch")]
        )
        for name in names:
            with self.subTest(patch=name):
                self.assertIn(f"`{name}`", NOTICE)
                patch = (ROOT / "patches" / name).read_text(encoding="utf-8")
                lines = patch.splitlines()
                self.assertTrue(lines[2].startswith("@@ -1,"))
                self.assertEqual(lines[3], " # SPDX-License-Identifier: Apache-2.0")
                self.assertEqual(
                    lines[4],
                    " # SPDX-FileCopyrightText: Copyright contributors to the vLLM project",
                )
                marker = "+# Modified by the dgqwen4 project to "
                self.assertEqual(patch.count(marker), 1)
                self.assertTrue(lines[5].startswith(marker))
                self.assertTrue(lines[5][len(marker) :].strip())

    def test_model_license_links_match_pinned_revisions(self):
        lock = json.loads((ROOT / "model.lock.json").read_bytes())
        self.assertIn("LICENSE", lock["files"])
        for role in ("base", "donor"):
            source = lock[role]
            url = f"https://huggingface.co/{source['repo']}/blob/{source['revision']}"
            self.assertIn(f"]({url}/LICENSE)", NOTICE)
