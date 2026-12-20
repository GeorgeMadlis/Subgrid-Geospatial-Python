"""Run a bounded numerical job locally or over SSH, retaining all outputs locally."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

WORKER = Path(__file__).with_name('tower_sequence.py')
OUT = WORKER.parents[1] / 'runs' / 'tower-placement'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
       '-o', 'ConnectTimeout=8', 'macmini']
PYTHON = '"$HOME/moss-probe-20261219/repo/.venv/bin/python"'


def run_job(job, mini):
    data = json.dumps(job, allow_nan=False, separators=(',', ':')).encode()
    source = WORKER.read_text()
    if mini:
        command = SSH + ['nice -n 10 ' + PYTHON + ' -B -c ' + shlex.quote(source)]
    else:
        command = [sys.executable, '-B', '-c', source]
    start = time.monotonic()
    proc = subprocess.run(command, input=data, capture_output=True, timeout=120)
    elapsed = time.monotonic() - start
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors='replace'))
    scores = json.loads(proc.stdout)
    if scores.keys() != job['profiles'].keys():
        raise ValueError('Missing or unexpected output profiles')
    for key, values in scores.items():
        if len(values) != len(job['profiles'][key]) or not all(0 <= p <= 1 + 1e-8 for p in values):
            raise ValueError(f'Invalid scores for {key}')
    return scores, {'host': 'macmini' if mini else 'local', 'seconds': elapsed,
                    'input_bytes': len(data), 'output_bytes': len(proc.stdout),
                    'worker_sha256': hashlib.sha256(source.encode()).hexdigest(),
                    'input_sha256': hashlib.sha256(data).hexdigest(),
                    'output_sha256': hashlib.sha256(proc.stdout).hexdigest()}


def benchmark():
    weights = [math.exp(0.7 * math.sin(i / 11)) for i in range(1200)]
    weights = [x / (sum(weights) / len(weights)) for x in weights]
    job = {'mass': [0.] * 20 + [1 / 81] * 81,
           'profiles': {str(i): weights[i:] + weights[:i] for i in range(48)}}
    local, here = run_job(job, False)
    remote, there = run_job(job, True)
    diff = max(abs(a - b) for k in local for a, b in zip(local[k], remote[k]))
    if diff > 1e-10:
        raise ValueError(f'Benchmark mismatch {diff}')
    return {'local': here, 'mini': there, 'max_abs_error': diff}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['benchmark', 'local', 'mini'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == 'benchmark':
        result = benchmark()
    else:
        scores, result = run_job(json.loads((OUT / 'job.json').read_text()), args.command == 'mini')
        (OUT / 'scores.json').write_text(json.dumps(scores, allow_nan=False, separators=(',', ':')))
    (OUT / (args.command + '.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
