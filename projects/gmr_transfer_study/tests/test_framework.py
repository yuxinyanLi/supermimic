"""Basic tests for the read-only experiment scaffold."""
import json
import subprocess
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class FrameworkTests(unittest.TestCase):
    def test_experiment_groups(self):
        p=json.loads((ROOT/"configs/experiment_plan.json").read_text(encoding="utf-8"))
        self.assertEqual([e["id"] for e in p["experiments"]],["E0","E1","E2"])
        self.assertEqual(p["training"]["candidate_num_envs"],8192)
    def test_describe_runs(self):
        p=subprocess.run([sys.executable,"-B",str(ROOT/"scripts/describe_experiment.py")],capture_output=True,text=True)
        self.assertEqual(p.returncode,0)
        self.assertIn("E2",p.stdout)
    def test_preflight_no_input_fails_safely(self):
        p=subprocess.run([sys.executable,"-B",str(ROOT/"scripts/preflight.py"),"--paths","configs/local_paths.example.json"],capture_output=True,text=True)
        self.assertEqual(p.returncode,2)
        self.assertIn("No training started",p.stdout)
if __name__=="__main__": unittest.main()
