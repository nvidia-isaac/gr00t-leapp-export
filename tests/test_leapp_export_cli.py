# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI discovery must work without installing the export dependencies."""

from pathlib import Path
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "export" / "export_with_leapp.py"


class ExportCliTest(unittest.TestCase):
    def test_help_without_site_packages(self):
        result = subprocess.run(
            [sys.executable, "-S", str(SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        for option in (
            "--model_path",
            "--dataset_path",
            "--embodiment_tag",
            "--video_backend",
            "--output_name",
            "--joint_config",
            "--cuda-capturable",
        ):
            with self.subTest(option=option):
                self.assertIn(option, result.stdout)
        self.assertIn("default:", result.stdout)
        self.assertIn("g1_joints.json", result.stdout)
        self.assertIn("g1_sim_joints.json", result.stdout)
        self.assertIn("README.md", result.stdout)

    def test_invalid_argument_before_loading_dependencies(self):
        result = subprocess.run(
            [sys.executable, "-S", str(SCRIPT), "--unknown-option"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments: --unknown-option", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_import_does_not_parse_arguments_or_load_dependencies(self):
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                "import runpy, sys; runpy.run_path(sys.argv[1])",
                str(SCRIPT),
                "--unknown-option",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
