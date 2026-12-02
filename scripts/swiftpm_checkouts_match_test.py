#!/usr/bin/env python3
"""Unit tests for scripts/swiftpm_checkouts_match.py."""

import json
import os
import tempfile
import unittest

from swiftpm_checkouts_match import checkouts_match


class SwiftPMCheckoutsMatchTest(unittest.TestCase):
    def _write_fixture(self, root: str, *, ws_rev: str = "abc123", ws_ver: str = "1.0.0", create_dir: bool = True):
        resolved_path = os.path.join(root, "Package.resolved")
        build_dir = os.path.join(root, ".build")
        os.makedirs(build_dir, exist_ok=True)
        if create_dir:
            os.makedirs(os.path.join(build_dir, "checkouts", "DemoPkg"), exist_ok=True)

        with open(resolved_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "pins": [
                        {
                            "identity": "demo-pkg",
                            "kind": "remoteSourceControl",
                            "location": "https://example.com/demo-pkg.git",
                            "state": {"revision": "abc123", "version": "1.0.0"},
                        }
                    ]
                },
                fh,
            )

        with open(os.path.join(build_dir, "workspace-state.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "object": {
                        "dependencies": [
                            {
                                "packageRef": {"identity": "demo-pkg"},
                                "subpath": "DemoPkg",
                                "state": {
                                    "checkoutState": {"revision": ws_rev, "version": ws_ver},
                                    "name": "sourceControlCheckout",
                                },
                            }
                        ]
                    }
                },
                fh,
            )
        return resolved_path, build_dir

    def test_exact_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            resolved_path, build_dir = self._write_fixture(tmp)
            self.assertTrue(checkouts_match(resolved_path, build_dir))

    def test_revision_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            resolved_path, build_dir = self._write_fixture(tmp, ws_rev="deadbeef")
            self.assertFalse(checkouts_match(resolved_path, build_dir))

    def test_version_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            resolved_path, build_dir = self._write_fixture(tmp, ws_ver="1.0.1")
            self.assertFalse(checkouts_match(resolved_path, build_dir))

    def test_missing_checkout_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            resolved_path, build_dir = self._write_fixture(tmp, create_dir=False)
            self.assertFalse(checkouts_match(resolved_path, build_dir))

    def test_missing_and_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            resolved_path = os.path.join(tmp, "Package.resolved")
            build_dir = os.path.join(tmp, ".build")
            self.assertFalse(checkouts_match(resolved_path, build_dir))

            os.makedirs(build_dir, exist_ok=True)
            with open(resolved_path, "w", encoding="utf-8") as fh:
                fh.write("{not valid json")
            with open(os.path.join(build_dir, "workspace-state.json"), "w", encoding="utf-8") as fh:
                fh.write("{}")
            self.assertFalse(checkouts_match(resolved_path, build_dir))


if __name__ == "__main__":
    unittest.main()
