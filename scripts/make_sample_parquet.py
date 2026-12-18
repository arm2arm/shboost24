#!/usr/bin/env python3
"""Create a small synthetic training set with the full SHBoost schema.

The output parquet contains every feature used by src/mlflowxgb.py plus all
label columns, so the training script can run end-to-end on it without
downloading the real (4 GB) training set from S3.

Usage:
    python3 scripts/make_sample_parquet.py [--n 2000] [--out data/sample.parq]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path so 'src' module can be found
sys.path.append(str(Path(__file__).parent.parent))
from src import constants

# Surveys present in the real training set. 'survey' is stored as bytes and is
# used by okay_condition().
SURVEYS = [b'Gaia-ESO', b'APOGEE', b'GALAH', b'RAVE', b'VMPs']


def main():
    p = argparse.ArgumentParser(description='Create a small synthetic SHBoost training set')
    p.add_argument('--n', type=int, default=2000, help='number of synthetic stars (default: 2000)')
    p.add_argument('--out', default='data/sample.parq', help='output parquet path (default: data/sample.parq)')
    p.add_argument('--seed', type=int, default=42, help='random seed (default: 42)')
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    n = args.n

    arr = {c: rng.normal(size=n).astype('float32') for c in constants.features}

    # Labels in physically reasonable ranges
    arr['dist50'] = rng.uniform(100.0, 5000.0, size=n).astype('float32')
    arr['av50'] = rng.uniform(0.0, 3.0, size=n).astype('float32')
    arr['teff50'] = rng.uniform(3500.0, 8000.0, size=n).astype('float32')
    arr['logg50'] = rng.uniform(3.0, 5.0, size=n).astype('float32')
    arr['met50'] = rng.uniform(-2.5, 0.4, size=n).astype('float32')
    arr['mass50'] = rng.uniform(0.5, 3.0, size=n).astype('float32')
    # metallicity uncertainties used by okay_condition() for met50
    arr['met16'] = (arr['met50'] - rng.uniform(0.02, 0.20, size=n)).astype('float32')
    arr['met84'] = (arr['met50'] + rng.uniform(0.02, 0.20, size=n)).astype('float32')

    df = pd.DataFrame(arr)
    df['survey'] = rng.choice(np.array(SURVEYS, dtype=object), size=n)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f'wrote {out} ({len(df)} rows, {len(df.columns)} columns)')


if __name__ == '__main__':
    main()
