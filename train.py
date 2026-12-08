"""Experimental grouped holdout benchmark; never tune on the holdout."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error,roc_auc_score,brier_score_loss
# Make src/ importable even if `pip install -e .` did not stick (common on macOS).
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent / 'src'))
from noaa_storm.core import load_details,TwoPartModel

def main(folder):
    d=load_details(folder);d=d[d.damage_usd.notna()].copy()
    # Group IDs are namespaced by year as a safeguard.
    groups=d.YEAR.astype(str)+'_'+d.EPISODE_ID.astype(str)
    train_idx,test_idx=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(d,groups=groups))
    tr,te=d.iloc[train_idx],d.iloc[test_idx]
    model=TwoPartModel().fit(tr)
    pred=model.predict(te)
    baseline=float(tr.damage_usd.median())
    print('Grouped holdout (exploratory; do not use for final model selection)')
    print('N train/test:',len(tr),len(te),'baseline median USD:',baseline)
    print('MAE baseline USD:',mean_absolute_error(te.damage_usd,np.full(len(te),baseline)))
    print('MAE two-part proxy USD:',mean_absolute_error(te.damage_usd,pred.illustrative_weighted_usd))
    y=(te.damage_usd>0).astype(int)
    print('Brier:',brier_score_loss(y,pred.prob_positive),'ROC AUC:',roc_auc_score(y,pred.prob_positive))
    print('WARNING: weighted amount is NOT a calibrated conditional expected damage.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');a=p.parse_args();main(a.data)
