"""Compiled Python files must never be tracked: they embed the builder's local paths."""

import pathlib
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


class NoTrackedBytecode(unittest.TestCase):
    def test_no_tracked_bytecode(self):
        tracked = subprocess.run(
            ["git", "ls-files", "*.pyc", "*.pyo"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout.split()
        self.assertEqual(tracked, [])


if __name__ == "__main__":
    unittest.main()
