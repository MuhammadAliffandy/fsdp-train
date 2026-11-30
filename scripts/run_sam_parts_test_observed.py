#!/usr/bin/env python3
"""Observe the immediate SIGTERM sender before loading evaluation libraries."""
import argparse
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--signal-report', type=Path, required=True)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    from fsdp_signal_provenance import install
    enabled = install(args.signal_report.resolve())
    print(f'SIGTERM sender observation enabled={enabled}; report={args.signal_report}', flush=True)
    evaluator = Path(__file__).with_name('evaluate_sam_parts_test.py').resolve()
    sys.argv = [str(evaluator), *arguments]
    runpy.run_path(str(evaluator), run_name='__main__')


if __name__ == '__main__':
    main()
