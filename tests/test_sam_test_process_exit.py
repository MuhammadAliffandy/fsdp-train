import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


class ProcessExitTests(unittest.TestCase):
    def run_child(self, command):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        prefix = Path(directory.name) / 'run'
        script = Path(__file__).resolve().parents[1] / 'scripts/watch_sam_parts_test_process.py'
        result = subprocess.run([sys.executable, str(script), '--record-prefix', str(prefix), '--', *command],
                                capture_output=True, text=True, timeout=15)
        record = json.loads(Path(str(prefix) + '.process_exit.json').read_text())
        return result, record

    def test_success_is_recorded(self):
        result, record = self.run_child([sys.executable, '-c', 'pass'])
        self.assertEqual(result.returncode, 0)
        self.assertEqual(record['returncode'], 0)
        self.assertIsNone(record['signal'])

    def test_nonzero_child_exit_is_propagated(self):
        result, record = self.run_child([sys.executable, '-c', 'raise SystemExit(7)'])
        self.assertEqual(result.returncode, 7)
        self.assertEqual(record['returncode'], 7)
        self.assertIsNone(record['signal'])

    @unittest.skipIf(sys.platform == 'win32', 'POSIX child signal semantics')
    def test_terminated_child_records_sigterm(self):
        result, record = self.run_child([sys.executable, '-c',
            'import os, signal; os.kill(os.getpid(), signal.SIGTERM)'])
        self.assertEqual(record['returncode'], -15)
        self.assertEqual(record['signal'], 'SIGTERM')
        self.assertEqual(result.returncode, 143)

    def test_start_failure_is_recorded(self):
        result, record = self.run_child(['/nonexistent/sam-evaluator-fixture'])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('supervisor_error', record)


class ObservedWorkerTests(unittest.TestCase):
    def test_observer_installed_before_evaluator_load_and_arguments_preserved(self):
        import importlib.util
        scripts = Path(__file__).resolve().parents[1] / 'scripts'
        spec = importlib.util.spec_from_file_location('observed_test_worker', scripts / 'run_sam_parts_test_observed.py')
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        events = []
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / 'signal.json'
            argv = ['worker', '--signal-report', str(report), '--', '--source-root', '/dataset with spaces',
                    '--output', '/private/output', '--device', 'cuda:0']
            original_path = list(sys.path)
            try:
                sys.path.insert(0, str(scripts))
                import fsdp_signal_provenance
                def execute(path, run_name):
                    events.append('evaluator')
                    self.assertEqual(Path(path).name, 'evaluate_sam_parts_test.py')
                    self.assertEqual(sys.argv[1:], argv[4:])
                with patch.object(sys, 'argv', argv), \
                     patch.object(fsdp_signal_provenance, 'install', side_effect=lambda p: events.append('observer') or True), \
                     patch.object(worker.runpy, 'run_path', side_effect=execute):
                    worker.main()
            finally:
                sys.path[:] = original_path
        self.assertEqual(events, ['observer', 'evaluator'])


if __name__ == '__main__':
    unittest.main()
