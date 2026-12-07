"""S3 transport behavior without importing or running scientific models."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


class ArchiveTests(unittest.TestCase):
    def test_launcher_rejects_budget_expansion_before_cloud_calls(self):
        import sys
        script = Path(__file__).resolve().parents[1]/'scripts/launch_objective_AWS.py'
        result = subprocess.run([sys.executable, str(script), '--archive-root',
            's3://research/run', '--subnet-id', 'subnet-example', '--max-wall-seconds', '6916'],
            text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('remaining approved', result.stderr)

    def test_sync_preserves_paths_excludes_its_log_and_propagates_failure(self):
        from map_dynamics.s3_archive import archive_directory

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'source with spaces'
            source.mkdir()
            (source/'checkpoint.pt').write_text('checkpoint')
            binary = root/'aws'
            binary.write_text('#!/usr/bin/env python3\nimport json,os,sys\n'
                'from pathlib import Path\n'
                'Path(os.environ["CAPTURE"]).write_text(json.dumps(sys.argv[1:]))\n'
                'sys.exit(int(os.environ.get("RESULT", "0")))\n')
            binary.chmod(0o700)
            capture = root/'arguments.json'
            with patch.dict(os.environ, PATH=str(root)+os.pathsep+os.environ['PATH'], CAPTURE=str(capture)):
                archive_directory(source, 's3://research/run', timeout=30)
                import json
                args = json.loads(capture.read_text())
                self.assertEqual(args[:4], ['s3', 'sync', str(source), 's3://research/run'])
                self.assertIn('archive.log', args)
                self.assertNotIn('--delete', args)
                with patch.dict(os.environ, RESULT='7'):
                    with self.assertRaises(subprocess.CalledProcessError) as failure:
                        archive_directory(source, 's3://research/run', timeout=30)
                self.assertEqual(failure.exception.returncode, 7)

    def test_non_aws_destination_is_rejected_before_execution(self):
        from map_dynamics.s3_archive import archive_directory

        for destination in ('gs://bucket/run', '/local/path', 's3://', 'https://bucket/run'):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                archive_directory(Path('/does-not-exist'), destination, timeout=3)


if __name__ == '__main__':
    unittest.main()
