#!/usr/bin/env python3
"""
TileLang kernel build script.
Generates GPU kernels for Metal/CUDA from Python DSL definitions.
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Build TileLang kernels")
    parser.add_argument("--backend", choices=["metal", "cuda"], default="metal")
    parser.add_argument("--out-dir", default="tilelang/out")
    args = parser.parse_args()

    print(f"Building TileLang kernels for {args.backend}...")
    print(f"Output directory: {args.out_dir}")
    print("Note: TileLang DSL integration not yet implemented.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
