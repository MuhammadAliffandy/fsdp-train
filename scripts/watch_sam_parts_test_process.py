#!/usr/bin/env python3
"""Run one evaluation child and record its exit status without retries."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import subprocess
import sys


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def memory_cgroup():
    try:
        relative = next(line.split(':', 2)[2] for line in Path('/proc/self/cgroup').read_text().splitlines()
                        if line.startswith('0::'))
        root = Path('/sys/fs/cgroup') / relative.lstrip('/')
        return {name: (root / name).read_text()[:4096].strip()
                for name in ('memory.max', 'memory.high', 'memory.current', 'memory.events')
                if (root / name).is_file()}
    except (OSError, StopIteration):
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-prefix', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('An evaluation command is required')
    args.record_prefix.parent.mkdir(parents=True, exist_ok=True)
    child_path = Path(str(args.record_prefix) + '.child.json')
    exit_path = Path(str(args.record_prefix) + '.process_exit.json')
    if child_path.exists() or exit_path.exists():
        raise FileExistsError('Choose a new record prefix')
    started = stamp()
    before = memory_cgroup()
    child = None
    received = []

    def forward(number, frame):
        received.append(signal.Signals(number).name)
        if child is not None and child.poll() is None:
            try:
                child.send_signal(number)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    try:
        child = subprocess.Popen(command)
        save(child_path, dict(pid=child.pid, command=command, started_utc=started, memory_cgroup=before))
        print(f'Evaluation child PID={child.pid}; status record={exit_path}', flush=True)
        code = child.wait()
        name = signal.Signals(-code).name if code < 0 else None
        record = dict(started_utc=started, ended_utc=stamp(), pid=child.pid, returncode=code,
                      signal=name, supervisor_received_signals=received,
                      memory_cgroup_before=before, memory_cgroup_after=memory_cgroup())
        save(exit_path, record)
        print(json.dumps(dict(evaluation_returncode=code, signal=name, process_exit=str(exit_path))), flush=True)
        return 128 - code if code < 0 else code
    except Exception as error:
        save(exit_path, dict(started_utc=started, ended_utc=stamp(), supervisor_error=str(error),
                             supervisor_received_signals=received))
        raise


if __name__ == '__main__':
    sys.exit(main())
