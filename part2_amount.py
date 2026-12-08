"""Part 2: positive damage magnitude, conditional on DAMAGE_PROPERTY > 0.
Run: python part2_amount.py --data data --out outputs/part2
2025 is held out. Missing and zero outcomes are NOT positive training examples.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error
# Make src/ importable even if `pip install -e .` did not stick (common on macOS).
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent / 'src'))
from noaa_storm.core import load_details, features, encoder

def main(data, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=load_details(data)
    pos=d[d.damage_usd.gt(0)].copy()
    train=pos[pos.YEAR.le(2024)].copy()
    test=pos[pos.YEAR.eq(2025)].copy()
    if train.empty or test.empty: raise ValueError('Need positive outcomes in train and 2025 test')
    Xtrain=features(train);Xtest=features(test)
    ytrain=train.damage_usd.to_numpy();ytest=test.damage_usd.to_numpy()
    log_train=np.log1p(ytrain)
    # Preselected hyperparameters; no test-year tuning.
    specs=[('ridge_alpha_10',Ridge(alpha=10.0)),('lasso_alpha_0_01',Lasso(alpha=0.01,max_iter=5000))]
    rows=[]
    predtab=pd.DataFrame({'year':test.YEAR.to_numpy(),'actual_usd':ytest,'event_type':test.EVENT_TYPE.to_numpy()})
    baseline={'zero':np.zeros(len(test)),'train_positive_median':np.full(len(test),np.median(ytrain)),
              'train_positive_mean':np.full(len(test),np.mean(ytrain))}
    for name,pred in baseline.items():
        predtab[name]=pred
    for name,est in specs:
        model=Pipeline([('encode',encoder()),('model',est)])
        model.fit(Xtrain,log_train)
        log_pred=model.predict(Xtest)
        # expm1 of fitted log target is a typical-amount proxy, NOT the arithmetic conditional mean.
        pred=np.expm1(np.clip(log_pred,0,30))
        predtab[name]=pred
    for name in list(baseline)+[name for name,_ in specs]:
        p=predtab[name].to_numpy()
        rows.append({'model':name,'train_positive_n':len(train),'test_positive_n':len(test),
            'test_mae_usd':mean_absolute_error(ytest,p),
            'test_rmse_usd':np.sqrt(mean_squared_error(ytest,p)),
            'test_log1p_mae':mean_absolute_error(np.log1p(ytest),np.log1p(p)),
            'mean_pred_usd':p.mean(),'mean_actual_usd':ytest.mean(),
            'mean_bias_usd':(p-ytest).mean()})
    scores=pd.DataFrame(rows).sort_values('test_log1p_mae')
    scores.to_csv(out/'positive_amount_metrics.csv',index=False)
    # Avoid writing individual-level observations into Git by default.
    yr=pos.groupby('YEAR').damage_usd.agg(['size','median','mean','sum'])
    yr.to_csv(out/'positive_damage_by_year.csv')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    axs[0].hist(np.log10(ytest),bins=55,color='#3979a7',edgecolor='white')
    axs[0].set(xlabel='log10(positive damage USD)',ylabel='Number of events',title='2025 positive damage distribution')
    axs[1].barh(scores.model,scores.test_log1p_mae,color='#3979a7')
    axs[1].set(xlabel='MAE of log1p(damage)',title='Positive-only test: 2025')
    fig.tight_layout();fig.savefig(out/'positive_amount_diagnostics.png',dpi=150);plt.close(fig)
    print('Positive records train:',len(train),'test:',len(test))
    print(scores.to_string(index=False,float_format=lambda v:f'{v:,.3f}'))
    print('\nIMPORTANT: Evaluation is conditional on observed positive damage.')
    print('Log-regression back-transformation is NOT a conditional mean in USD.')
    print('Test year 2025 was not used for fitting or hyperparameter selection.')
    return scores

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--out',default='outputs/part2')
    a=p.parse_args();main(a.data,a.out)
