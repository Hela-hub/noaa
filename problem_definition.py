"""Reproduce every number in the Problem Definition Report.

Run from the project root (after `python fetch_data.py`):
    python problem_definition.py --data data --out outputs/problem_definition

Prints each figure next to the report section it belongs to and writes
`report_numbers.csv` plus the tables behind them. Uses the pinned NOAA
releases in data/, so numbers can differ slightly from older releases.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from noaa_storm.core import STATES, damage_usd

COLS = ['YEAR', 'STATE', 'EVENT_TYPE', 'MONTH_NAME', 'EPISODE_ID', 'EVENT_ID', 'DAMAGE_PROPERTY']
MONTHS = {m: i for i, m in enumerate(['January', 'February', 'March', 'April', 'May', 'June', 'July',
                                      'August', 'September', 'October', 'November', 'December'], 1)}


def load_all(folder):
    """All rows (states, territories, marine zones) of every details file in folder."""
    files = sorted(Path(folder).glob('StormEvents_details*.csv'))
    if not files:
        raise FileNotFoundError(f'No StormEvents_details CSVs in {folder}')
    frames = [pd.read_csv(f, usecols=COLS, low_memory=False).assign(FILE=f.name) for f in files]
    d = pd.concat(frames, ignore_index=True)
    if d.EVENT_ID.duplicated().any():
        raise ValueError('Duplicate EVENT_ID: keep one release per year in data/')
    d['MONTH'] = d.MONTH_NAME.map(MONTHS)
    d['damage_usd'] = d.DAMAGE_PROPERTY.map(damage_usd)
    d.loc[d.damage_usd < 0, 'damage_usd'] = np.nan
    return d, files


def main(data, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d, files = load_all(data)
    rows = []

    def put(section, name, value):
        rows.append({'section': section, 'quantity': name, 'value': value})
        print(f'[{section}] {name}: {value}')

    # 1.2 Size
    put('1.2', 'details files', ', '.join(f.name for f in files))
    put('1.2', 'details rows, all years in data/', len(d))
    put('1.2', 'details files size (MiB)', round(sum(f.stat().st_size for f in files) / 2**20, 1))
    put('1.2', 'details columns in file', len(pd.read_csv(files[0], nrows=0).columns))
    put('1.2', 'details columns used', len(COLS))
    sample = d[d.YEAR.between(2021, 2025)]
    put('1.2', 'event records 2021-2025 (all areas)', len(sample))
    put('1.2', 'event records 2026 hold-out (all areas)', int((d.YEAR == 2026).sum()))
    put('1.2', '2026 months present', ', '.join(map(str, sorted(d.loc[d.YEAR == 2026, 'MONTH'].dropna().unique()))))

    # 1.3 Structure
    put('1.3', 'distinct EVENT_ID 2021-2025', sample.EVENT_ID.nunique())
    ep = sample.groupby(['YEAR', 'EPISODE_ID']).size()
    put('1.3', 'distinct (year, EPISODE_ID) 2021-2025', len(ep))
    put('1.3', 'share of events in multi-event episodes', round(ep[ep > 1].sum() / len(sample), 4))

    # 1.4 Variables (50 states)
    s50 = sample[sample.STATE.isin(STATES)].copy()
    put('1.4', '50-state records 2021-2025', len(s50))
    by_state = s50.groupby('STATE').damage_usd.sum().sort_values(ascending=False)
    by_state.to_csv(out / 'damage_by_state.csv')
    for st in by_state.index[:3]:
        put('1.4', f'total property damage {st} (USD bn)', round(by_state[st] / 1e9, 2))
    hur = s50[s50.EVENT_TYPE.str.contains('Hurricane', case=False, na=False)]
    put('1.4', 'hurricane records', len(hur))
    put('1.4', 'hurricane damage (USD bn)', round(hur.damage_usd.sum() / 1e9, 2))
    put('1.4', 'distinct event types', s50.EVENT_TYPE.nunique())

    # 1.5 Missingness (all areas, as in the report)
    put('1.5', 'missing damage, all records 2021-2025 (%)', round(sample.damage_usd.isna().mean() * 100, 1))
    miss_type = sample.groupby('EVENT_TYPE').agg(n=('EVENT_ID', 'size'), missing=('damage_usd', lambda x: x.isna().mean()))
    miss_type.sort_values('n', ascending=False).to_csv(out / 'missing_by_event_type.csv')
    for t in ['Strong Wind', 'Tornado', 'Flood', 'Flash Flood', 'Hail']:
        if t in miss_type.index:
            put('1.5', f'missing damage, {t} (%)', round(miss_type.loc[t, 'missing'] * 100, 1))
    miss_state = s50.groupby('STATE').damage_usd.apply(lambda x: x.isna().mean()).sort_values()
    miss_state.to_csv(out / 'missing_by_state.csv')
    put('1.5', f'lowest missing state: {miss_state.index[0]} (%)', round(miss_state.iloc[0] * 100, 1))
    put('1.5', f'highest missing state: {miss_state.index[-1]} (%)', round(miss_state.iloc[-1] * 100, 1))

    # 1.6 Outliers and quality (50 states, observed damage)
    obs = s50[s50.damage_usd.notna()]
    pos = obs[obs.damage_usd > 0]
    put('1.6', 'median damage, observed (USD)', float(obs.damage_usd.median()))
    top = obs.loc[obs.damage_usd.idxmax()]
    put('1.6', 'maximum damage (USD bn)', round(top.damage_usd / 1e9, 2))
    put('1.6', 'maximum record', f'{top.STATE}, {top.EVENT_TYPE}, {int(top.YEAR)}')
    share = obs.groupby('STATE').damage_usd.agg(lambda x: x.max() / x.sum() if x.sum() else np.nan)
    for st in ['HAWAII', 'COLORADO']:
        put('1.6', f'largest record share of {st} total (%)', round(share[st] * 100, 1))
    med_year = pos.groupby('YEAR').damage_usd.median()
    put('1.6', 'median positive damage by year (USD)', med_year.to_dict())
    # heaping: share of positive values that are round thousands of 5,000 or 10,000
    put('1.6', 'positive damages exactly 5,000 or 10,000 (%)',
        round(pos.damage_usd.isin([5000, 10000]).mean() * 100, 1))
    tot_year = obs.groupby('YEAR').damage_usd.sum() / 1e9
    put('1.6', 'total observed damage by year (USD bn)', tot_year.round(2).to_dict())

    # 1.8 Signal and noise
    k = max(1, int(np.ceil(len(obs) * 0.01)))
    top1 = obs.damage_usd.nlargest(k).sum() / obs.damage_usd.sum()
    put('1.8', 'top 1% of observed records: share of total damage (%)', round(top1 * 100, 1))
    put('1.8', 'positive share among observed (%)', round((obs.damage_usd > 0).mean() * 100, 1))

    # 2.2 Predictive unit
    sm = s50.groupby(['STATE', 'YEAR', 'MONTH']).damage_usd.sum(min_count=1)
    grid = len(STATES) * 12 * 5
    put('2.2', 'state x month cells 2021-2025 (possible)', grid)
    put('2.2', 'state x month cells with any reported event', len(sm))
    full = sm.reindex(pd.MultiIndex.from_product([sorted(STATES), range(2021, 2026), range(1, 13)],
                                                 names=['STATE', 'YEAR', 'MONTH']))
    put('2.2', 'state x month cells with zero or no recorded damage (%)',
        round((full.fillna(0) == 0).mean() * 100, 1))

    pd.DataFrame(rows).to_csv(out / 'report_numbers.csv', index=False)
    print('Saved to', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--out', default='outputs/problem_definition')
    a = p.parse_args()
    main(a.data, a.out)
