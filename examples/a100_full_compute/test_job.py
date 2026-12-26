"""Real failure paths only. These tests never create CUDA evidence."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from job_receipt import check

HERE = Path(__file__).resolve().parent


class JobTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_entrypoints_parse(self):
        for name in ("gate.sh", "job.sh", "profile.sh", "env_report.sh"):
            subprocess.run(["bash", "-n", HERE / name], check=True)

    def test_empty_assignment_stays_hidden(self):
        out = self.root / "fresh"
        result = subprocess.run(
            ["bash", HERE / "profile.sh", HERE, out],
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "PROFILE": "0",
                "SOAK_SECONDS": "0",
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 74, result.stderr)
        self.assertIn("CUDA_VISIBLE_DEVICES is empty", result.stderr)
        self.assertFalse((out / "mode-05.json").exists())

    def test_job_input_failure_and_no_reuse(self):
        target = self.root / "job"
        command = ["bash", HERE / "job.sh", target]
        env = {**os.environ, "TENSORFEM_SOURCE": "", "CUDA_VISIBLE_DEVICES": ""}

        def invoke():
            return subprocess.run(command, env=env, capture_output=True, timeout=10)

        self.assertEqual(invoke().returncode, 64)
        status = (target / "job-status.json").read_bytes()
        self.assertEqual(json.loads(status), {"stage": "inputs", "exit_code": 64})
        self.assertFalse((target / "run" / "receipt.json").exists())
        self.assertNotEqual(invoke().returncode, 0)
        self.assertEqual((target / "job-status.json").read_bytes(), status)

    def test_missing_evidence_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing or empty"):
            check(self.root, True, 0)
        self.assertFalse((self.root / "receipt.json").exists())
