"""NOAA storm data preparation and a two-part damage model."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge

STATES = {
'ALABAMA','ALASKA','ARIZONA','ARKANSAS','CALIFORNIA','COLORADO','CONNECTICUT','DELAWARE','FLORIDA','GEORGIA','HAWAII','IDAHO','ILLINOIS','INDIANA','IOWA','KANSAS','KENTUCKY','LOUISIANA','MAINE','MARYLAND','MASSACHUSETTS','MICHIGAN','MINNESOTA','MISSISSIPPI','MISSOURI','MONTANA','NEBRASKA','NEVADA','NEW HAMPSHIRE','NEW JERSEY','NEW MEXICO','NEW YORK','NORTH CAROLINA','NORTH DAKOTA','OHIO','OKLAHOMA','OREGON','PENNSYLVANIA','RHODE ISLAND','SOUTH CAROLINA','SOUTH DAKOTA','TENNESSEE','TEXAS','UTAH','VERMONT','VIRGINIA','WASHINGTON','WEST VIRGINIA','WISCONSIN','WYOMING'}
FEATURES=['STATE','EVENT_TYPE','MONTH']
COLS=['YEAR','STATE','EVENT_TYPE','MONTH_NAME','BEGIN_DATE_TIME','EPISODE_ID','EVENT_ID','DAMAGE_PROPERTY']
MONTHS={m:i for i,m in enumerate(['January','February','March','April','May','June','July','August','September','October','November','December'],1)}

def damage_usd(value):
    if pd.isna(value) or str(value).strip()=='': return np.nan
    v=str(value).strip().upper().replace(',','')
    m=re.fullmatch(r'([+-]?\d+(?:\.\d+)?)\s*([KMB]?)',v)
    if not m:return np.nan
    return float(m.group(1))*{'':1,'K':1e3,'M':1e6,'B':1e9}[m.group(2)]

def load_details(folder, first_year=2021, last_year=2025):
    files=sorted(Path(folder).glob('StormEvents_details*.csv'))
    frames=[]
    for f in files:
        d=pd.read_csv(f,usecols=lambda c:c in COLS,low_memory=False)
        d=d[d.YEAR.between(first_year,last_year) & d.STATE.isin(STATES)].copy()
        if len(d):frames.append(d)
    if not frames:raise FileNotFoundError(f'No NOAA details CSV files for {first_year}-{last_year} in data directory')
    d=pd.concat(frames,ignore_index=True)
    if d.EVENT_ID.duplicated().any():raise ValueError('Duplicate EVENT_ID found; check file versions')
    d['MONTH']=d.MONTH_NAME.map(MONTHS)
    d['damage_usd']=d.DAMAGE_PROPERTY.map(damage_usd)
    d.loc[d.damage_usd<0,'damage_usd']=np.nan
    return d

def features(d):
    return d[FEATURES].assign(STATE=lambda x:x.STATE.astype(str),EVENT_TYPE=lambda x:x.EVENT_TYPE.astype(str),MONTH=lambda x:x.MONTH.astype(str))

def encoder():
    return ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),FEATURES)])

class TwoPartModel:
    """P(Y>0|X) times a conditional positive-amount model.

    The positive amount uses expm1(log model) as a *typical* positive amount,
    not an unbiased conditional mean. The expected-dollar figure is therefore
    an illustrative proxy, not a calibrated actuarial expectation.
    """
    def __init__(self,alpha=10.0):
        self.classifier=Pipeline([('prep',encoder()),('model',LogisticRegression(max_iter=700))])
        self.amount=Pipeline([('prep',encoder()),('model',Ridge(alpha=alpha))])
    def fit(self,d):
        d=d[d.damage_usd.notna()].copy()
        if not ((d.damage_usd>0).any() and (d.damage_usd==0).any()):raise ValueError('Need zero and positive observed damages')
        self.classifier.fit(features(d),(d.damage_usd>0).astype(int))
        positive=d[d.damage_usd>0]
        self.amount.fit(features(positive),np.log1p(positive.damage_usd))
        return self
    def predict(self,d):
        x=features(d)
        p=self.classifier.predict_proba(x)[:,1]
        typical=np.expm1(self.amount.predict(x)).clip(min=0)
        return pd.DataFrame({'prob_positive':p,'typical_positive_usd':typical,'illustrative_weighted_usd':p*typical},index=d.index)
