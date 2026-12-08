"""Reproducible NOAA EDA. Run: python eda.py --data data --out outputs"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Make src/ importable even if `pip install -e .` did not stick (common on macOS).
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent / 'src'))
from noaa_storm.core import load_details

def main(data,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df=load_details(data)
    known=df[df.damage_usd.notna()].copy()
    byyear=df.groupby('YEAR').agg(events=('EVENT_ID','size'),missing=('damage_usd',lambda x:x.isna().mean()),known=('damage_usd','count'),total_usd=('damage_usd','sum'))
    byyear['zero_among_known']=known.groupby('YEAR').damage_usd.apply(lambda x:(x==0).mean())
    byyear['largest_event_share']=known.groupby('YEAR').damage_usd.apply(lambda x:x.max()/x.sum() if x.sum() else np.nan)
    byyear.to_csv(out/'year_summary.csv')
    print('Sample:',len(df),'events; missing:',round(df.damage_usd.isna().mean()*100,2),'%')
    print(byyear.to_string())
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    byyear.events.plot.bar(ax=ax[0,0],title='Reported events by year')
    (byyear.total_usd/1e9).plot.bar(ax=ax[0,1],title='Total observed damage (USD billions)')
    (byyear.missing*100).plot.bar(ax=ax[1,0],title='Missing damage (%)')
    (byyear.largest_event_share*100).plot.bar(ax=ax[1,1],title='Largest event share of annual damage (%)')
    for a in ax.flat:a.tick_params(axis='x',rotation=0);a.set_xlabel('')
    fig.tight_layout();fig.savefig(out/'01_years.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    positive=known.loc[known.damage_usd>0,'damage_usd']
    ax[0].hist(np.log10(positive),bins=65);ax[0].set(xlabel='log10(positive damage USD)',ylabel='Events',title='Positive damage distribution')
    bytype=known.groupby('EVENT_TYPE').agg(events=('EVENT_ID','size'),damage=('damage_usd','sum')).sort_values('damage',ascending=False)
    bytype.to_csv(out/'event_type_summary.csv')
    (bytype.damage.head(12).sort_values()/1e9).plot.barh(ax=ax[1],title='Highest damage event types (USD bn)')
    fig.tight_layout();fig.savefig(out/'02_distribution_types.png',dpi=160);plt.close(fig)
    df['month']=df.MONTH
    season=df.groupby('month').agg(events=('EVENT_ID','size'),missing=('damage_usd',lambda x:x.isna().mean()),total=('damage_usd','sum'))
    season.to_csv(out/'month_summary.csv')
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    season.events.plot(ax=ax[0],marker='o',title='Monthly event frequency')
    (season.total/1e9).plot(ax=ax[1],marker='o',title='Observed monthly damage (USD bn)')
    for a in ax:a.set_xticks(range(1,13));a.set_xlabel('Month')
    fig.tight_layout();fig.savefig(out/'03_seasonality.png',dpi=160);plt.close(fig)
    state=df.groupby('STATE').agg(events=('EVENT_ID','size'),missing=('damage_usd',lambda x:x.isna().mean()),total=('damage_usd','sum'))
    state.to_csv(out/'state_summary.csv')
    type_missing=df.groupby('EVENT_TYPE').agg(events=('EVENT_ID','size'),missing=('damage_usd',lambda x:x.isna().mean())).sort_values('events',ascending=False)
    type_missing.to_csv(out/'missing_by_type.csv')
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    (state.sort_values('events',ascending=False).head(15).sort_values('missing').missing*100).plot.barh(ax=ax[0],title='Missing damage by state (15 most events)')
    (type_missing.head(15).sort_values('missing').missing*100).plot.barh(ax=ax[1],title='Missing damage by event type (15 most events)')
    fig.tight_layout();fig.savefig(out/'04_missingness.png',dpi=160);plt.close(fig)
    ep=df.groupby(['YEAR','EPISODE_ID']).size()
    pd.DataFrame({'metric':['events','episodes','fraction_in_multi_event_episodes','missing_damage_fraction','zero_fraction_among_known','positive_damage_p99_usd'], 'value':[len(df),len(ep),ep[ep>1].sum()/len(df),df.damage_usd.isna().mean(),(known.damage_usd==0).mean(),positive.quantile(.99)]}).to_csv(out/'key_metrics.csv',index=False)
    print('Saved figures and tables to',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--out',default='outputs');a=p.parse_args();main(a.data,a.out)
