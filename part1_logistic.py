"""Part 1 of the NOAA two-part model: probability of observed positive damage.

Run from project root: python part1_logistic.py --data data --out outputs/part1
Missing damage is UNKNOWN, never coded as zero. Test year 2025 is held out.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             log_loss, confusion_matrix, precision_score, recall_score,
                             balanced_accuracy_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.calibration import calibration_curve
# Make src/ importable even if `pip install -e .` did not stick (common on macOS).
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent / 'src'))
from noaa_storm.core import load_details, features, FEATURES


def make_model(C=1.0):
    return Pipeline([
        ('prep', ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), FEATURES)])),
        ('logit', LogisticRegression(C=C, max_iter=1000, solver='lbfgs')),
    ])


def score(model, df, name, out):
    y = (df.damage_usd > 0).astype(int).to_numpy()
    p = model.predict_proba(features(df))[:, 1]
    label = (p >= 0.5).astype(int)
    cm = confusion_matrix(y, label, labels=[0, 1])
    metrics = {'sample': name, 'n': len(y), 'positive_rate': float(y.mean()),
               'predicted_positive_mean': float(p.mean()),
               'roc_auc': float(roc_auc_score(y, p)),
               'average_precision': float(average_precision_score(y, p)),
               'brier': float(brier_score_loss(y, p)),
               'log_loss': float(log_loss(y, p)),
               'precision_at_0_5': float(precision_score(y, label, zero_division=0)),
               'recall_at_0_5': float(recall_score(y, label, zero_division=0)),
               'balanced_accuracy_at_0_5': float(balanced_accuracy_score(y, label)),
               'tn': int(cm[0, 0]), 'fp': int(cm[0, 1]),
               'fn': int(cm[1, 0]), 'tp': int(cm[1, 1])}
    pd.DataFrame({'y': y, 'p': p, 'year': df.YEAR.to_numpy()}).to_csv(out / f'{name}_predictions.csv', index=False)
    frac, avg = calibration_curve(y, p, n_bins=10, strategy='quantile')
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Perfect calibration')
    ax.plot(avg, frac, 'o-', label=name)
    ax.set(xlabel='Mean predicted probability', ylabel='Observed positive-damage fraction',
           title=f'Calibration: {name}', xlim=(0, 1), ylim=(0, 1))
    ax.legend(); fig.tight_layout(); fig.savefig(out / f'{name}_calibration.png', dpi=160); plt.close(fig)
    return metrics


def main(data, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    d = load_details(data)
    d['damage_observed'] = d.damage_usd.notna()
    d['positive_observed'] = d.damage_usd.gt(0).where(d.damage_observed, np.nan)
    summary = d.groupby('YEAR').agg(n=('EVENT_ID', 'size'),
        missing_rate=('damage_observed', lambda s: 1-s.mean()),
        positive_rate_among_observed=('positive_observed', 'mean'))
    summary.to_csv(out / 'missingness_by_year.csv')
    for col in ['STATE', 'EVENT_TYPE']:
        tab = d.groupby(col).agg(n=('EVENT_ID', 'size'),
            missing_rate=('damage_observed', lambda s: 1-s.mean()),
            positive_rate_among_observed=('positive_observed', 'mean'))
        tab.sort_values('n', ascending=False).to_csv(out / f'missingness_by_{col.lower()}.csv')
    known = d[d.damage_observed].copy()
    train = known[known.YEAR <= 2024].copy()
    test = known[known.YEAR == 2025].copy()
    # Fixed regularization; no tuning or model selection on 2025.
    model = make_model(C=1.0).fit(features(train), (train.damage_usd > 0).astype(int))
    result = [score(model, test, 'temporal_2025', out)]
    # Complementary retrospective, episode-aware diagnostic, not future performance.
    group = known.YEAR.astype(str) + '_' + known.EPISODE_ID.astype(str)
    a, b = next(GroupShuffleSplit(test_size=.2, random_state=42).split(known, groups=group))
    group_model = make_model(C=1.0).fit(features(known.iloc[a]),
                                          (known.iloc[a].damage_usd > 0).astype(int))
    result.append(score(group_model, known.iloc[b], 'group_holdout', out))
    pd.DataFrame(result).to_csv(out / 'classification_metrics.csv', index=False)
    print('All rows:', len(d), 'observed outcomes:', len(known))
    print(summary.to_string())
    print(pd.DataFrame(result).to_string(index=False))
    print('IMPORTANT: Metrics condition on damage being observed; missingness can bias results.')
    print('2025 is never used to fit or tune the temporal model.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    parser.add_argument('--out', default='outputs/part1')
    args = parser.parse_args(); main(args.data, args.out)
