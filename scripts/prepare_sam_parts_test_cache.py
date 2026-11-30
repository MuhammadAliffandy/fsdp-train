#!/usr/bin/env python3
"""Prepare original test CT/GT and frozen per-class ROI caches without CUDA inference."""
from pathlib import Path

from evaluate_sam_parts_test import frozen_parser
from sam_parts_test_cache import prepare


def main():
    parser = frozen_parser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu-threads', type=int, choices=range(1, 65), default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.source_root = args.source_root.expanduser().resolve()
    prepare(args)


if __name__ == '__main__':
    main()
