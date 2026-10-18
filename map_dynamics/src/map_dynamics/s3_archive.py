"""Bounded incremental S3 uploads. No scientific dependencies or provider fallback."""
from pathlib import Path
import subprocess
from urllib.parse import urlsplit


def archive_directory(source, destination, *, timeout):
    """Upload one output directory; a failed upload must fail the caller."""
    uri = urlsplit(destination)
    if uri.scheme != 's3' or not uri.netloc or not uri.path.strip('/'):
        raise ValueError('An AWS S3 bucket and run prefix are required')
    source = Path(source)
    with (source/'archive.log').open('a') as log:
        subprocess.run(['aws', 's3', 'sync', str(source), destination,
            '--exclude', 'archive.log', '--no-progress', '--only-show-errors',
            '--cli-connect-timeout', '10', '--cli-read-timeout', '30'],
            stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
