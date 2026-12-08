"""Save the validated-split Part 1 classifier for the dashboard.

Only load the resulting joblib artifact if it was created locally and is trusted.
"""
import argparse
from pathlib import Path
import joblib
# Make src/ importable even if `pip install -e .` did not stick (common on macOS).
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent / 'src'))
from noaa_storm.core import load_details, features
from part1_logistic import make_model


def main(data='data', out='models/part1_logistic.joblib'):
    df = load_details(data)
    train = df[df.damage_usd.notna() & df.YEAR.le(2024)].copy()
    if train.empty:
        raise ValueError('No observed training outcomes in 2021–2024')
    model = make_model(C=1.0)
    model.fit(features(train), train.damage_usd.gt(0).astype(int))
    destination = Path(out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
    print(f'Saved classifier to {destination} (trained on {len(train):,} observed events, 2021–2024).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    parser.add_argument('--out', default='models/part1_logistic.joblib')
    args = parser.parse_args()
    main(args.data, args.out)
