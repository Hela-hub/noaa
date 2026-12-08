"""Build the data for Q3: tornado warning lead time vs injuries and deaths.

How to run (from the project root, inside the virtual environment):
    python tornado_leadtime.py

It needs internet access the first time (about 500 small downloads, around
10-20 minutes). Downloads are saved in data/iem_cow/, so a second run is fast
and works offline.

What it does, step by step:
    1. Takes every tornado from the NOAA details files, 2021-2025.
    2. Downloads, for each NWS forecast office and year, the IEM "Cow" warning
       verification (Iowa Environmental Mesonet, Iowa State University). Cow
       lists every tornado *report* and says whether a tornado warning was in
       force at that moment and for how many minutes (the lead time).
    3. Matches each NOAA tornado to the Cow reports close to it in time and
       space, and takes the lead time of the earliest matched report.
    4. Saves one row per NOAA tornado to data/tornado_leadtime.csv.

Matching rule (written down before looking at results):
    a report matches a NOAA tornado if it is within 15 km of the tornado's
    path (straight line from begin to end point) and its time is between
    15 minutes before the tornado begins and 15 minutes after it ends.
    15 km is the same buffer Cow itself uses around warnings.
    Earliest matched report warned   -> lead time = its lead time (minutes)
    Earliest matched report unwarned -> lead time = 0, warned = False
    No report matched                -> lead time unknown (left empty)

Libraries: pandas, numpy and the Python standard library (urllib, json).
Source: https://mesonet.agron.iastate.edu/cow/ (API: /api/1/cow.json)
"""
import json
import time
import urllib.parse
import ssl
import urllib.request
from pathlib import Path

import certifi
import numpy as np
import pandas as pd

# Make src/ importable even if `pip install -e .` did not stick (common on macOS).
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent / 'src'))
from noaa_storm.core import STATES
from models import lead_time_bin

# Use certifi's certificates: macOS Python often has none (CERTIFICATE_VERIFY_FAILED).
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
DATA = Path('data')
CACHE = DATA / 'iem_cow'
OUT = DATA / 'tornado_leadtime.csv'
YEARS = range(2021, 2026)          # 2026 stays out of sample
COW_API = 'https://mesonet.agron.iastate.edu/api/1/cow.json'
BUFFER_KM = 15
WINDOW_MIN = 15

NOAA_COLUMNS = ['EVENT_ID', 'EPISODE_ID', 'YEAR', 'MONTH_NAME', 'STATE', 'WFO', 'EVENT_TYPE',
                'BEGIN_DATE_TIME', 'END_DATE_TIME', 'CZ_TIMEZONE',
                'BEGIN_LAT', 'BEGIN_LON', 'END_LAT', 'END_LON',
                'TOR_F_SCALE', 'TOR_LENGTH', 'TOR_WIDTH', 'INJURIES_DIRECT', 'DEATHS_DIRECT']


# ---------------------------------------------------------------------------
# 1. NOAA tornadoes
# ---------------------------------------------------------------------------
def to_utc(local_text, timezone):
    """NOAA times are local *standard* time, e.g. '06-MAY-24 17:41:00' with
    CZ_TIMEZONE 'CST-6'. UTC = local time minus the offset (-6 -> add 6 hours)."""
    local = pd.to_datetime(local_text, format='%d-%b-%y %H:%M:%S')
    offset_hours = timezone.str.extract(r'([+-]\d+)$')[0].astype(float)
    return local - pd.to_timedelta(offset_hours, unit='h')


def load_tornadoes(folder=DATA):
    files = sorted(Path(folder).glob('StormEvents_details*.csv'))
    if not files:  # clear message instead of pandas' "No objects to concatenate"
        raise FileNotFoundError(f'No StormEvents_details CSVs in {folder}/. Run: python fetch_data.py')
    frames = []
    for f in files:
        d = pd.read_csv(f, usecols=NOAA_COLUMNS, low_memory=False)
        frames.append(d[(d.EVENT_TYPE == 'Tornado') & d.YEAR.isin(YEARS) & d.STATE.isin(STATES)])
    t = pd.concat(frames, ignore_index=True)
    t['begin_utc'] = to_utc(t.BEGIN_DATE_TIME, t.CZ_TIMEZONE)
    t['end_utc'] = to_utc(t.END_DATE_TIME, t.CZ_TIMEZONE)
    t['HOUR'] = pd.to_datetime(t.BEGIN_DATE_TIME, format='%d-%b-%y %H:%M:%S').dt.hour  # local
    t['CASUALTIES'] = t.INJURIES_DIRECT + t.DEATHS_DIRECT
    return t


# ---------------------------------------------------------------------------
# 2. IEM Cow downloads
# ---------------------------------------------------------------------------
def download_cow(wfo, year):
    """One office, one year of tornado warnings and tornado reports. Cached."""
    path = CACHE / f'{wfo}_{year}.json'
    if path.exists():
        return json.loads(path.read_text())
    query = urllib.parse.urlencode({
        'wfo': wfo, 'phenomena': 'TO', 'lsrtype': 'TO',
        'begints': f'{year}-01-01T00:00Z', 'endts': f'{year + 1}-01-01T00:00Z'})
    request = urllib.request.Request(f'{COW_API}?{query}', headers={'User-Agent': 'noaa-student-project'})
    for attempt in range(4):                       # retry a few times, waiting longer each time
        try:
            with urllib.request.urlopen(request, timeout=120, context=SSL_CONTEXT) as response:
                result = json.loads(response.read())
            path.write_text(json.dumps(result))
            time.sleep(1)                          # be polite to the server
            return result
        except Exception as error:                 # network hiccup or server busy
            print(f'  {wfo} {year}: {error}; retrying')
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'Could not download Cow data for {wfo} {year}')


def cow_reports(result):
    """The 'stormreports' part of a Cow answer as a table."""
    rows = [f['properties'] for f in result['stormreports']['features']]
    if not rows:
        return pd.DataFrame()
    r = pd.DataFrame(rows)[['valid', 'lat0', 'lon0', 'wfo', 'warned', 'leadtime', 'events']]
    r['valid'] = pd.to_datetime(r.valid).dt.tz_localize(None)   # already UTC
    return r


def all_reports(offices):
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, wfo in enumerate(offices, 1):
        for year in YEARS:
            frames.append(cow_reports(download_cow(wfo, year)))
        print(f'  offices done: {i}/{len(offices)}', end='\r')
    print()
    reports = pd.concat(frames, ignore_index=True)
    # A report near an office border can come back for both offices: keep it once.
    return reports.drop_duplicates(['valid', 'lat0', 'lon0'])


# ---------------------------------------------------------------------------
# 3. Matching tornadoes to reports
# ---------------------------------------------------------------------------
def distance_to_path_km(lat, lon, lat1, lon1, lat2, lon2):
    """Distance (km) from a point to the straight path begin->end, using a flat
    map around the tornado (accurate enough at 15 km)."""
    km_lat = 111.2
    km_lon = 111.2 * np.cos(np.radians(lat1))
    px, py = (lon - lon1) * km_lon, (lat - lat1) * km_lat
    dx, dy = (lon2 - lon1) * km_lon, (lat2 - lat1) * km_lat
    length2 = dx ** 2 + dy ** 2
    share = np.where(length2 > 0, ((px * dx + py * dy) / np.where(length2 > 0, length2, 1)).clip(0, 1), 0)
    return np.hypot(px - share * dx, py - share * dy)


def match(tornadoes, reports):
    # Candidate pairs: same UTC day (or the day after, for tornadoes near midnight).
    t = tornadoes.assign(day=tornadoes.begin_utc.dt.floor('D'))
    r = pd.concat([reports.assign(day=reports.valid.dt.floor('D')),
                   reports.assign(day=reports.valid.dt.floor('D') - pd.Timedelta(days=1))])
    pairs = t[['EVENT_ID', 'day', 'begin_utc', 'end_utc', 'BEGIN_LAT', 'BEGIN_LON', 'END_LAT', 'END_LON']] \
        .merge(r, on='day')

    in_time = pairs.valid.between(pairs.begin_utc - pd.Timedelta(minutes=WINDOW_MIN),
                                  pairs.end_utc + pd.Timedelta(minutes=WINDOW_MIN))
    end_lat = pairs.END_LAT.fillna(pairs.BEGIN_LAT)
    end_lon = pairs.END_LON.fillna(pairs.BEGIN_LON)
    dist = distance_to_path_km(pairs.lat0, pairs.lon0, pairs.BEGIN_LAT, pairs.BEGIN_LON, end_lat, end_lon)
    pairs = pairs[in_time & (dist <= BUFFER_KM)]

    # Earliest matched report per tornado.
    # drop_duplicates keeps whole rows (groupby.first() would mix columns of
    # different reports when a value is missing).
    first = pairs.sort_values('valid').drop_duplicates('EVENT_ID').set_index('EVENT_ID')
    summary = pd.DataFrame({
        'n_reports_matched': pairs.groupby('EVENT_ID').size(),
        'warned': first.warned.astype(bool),
        'lead_time_min': np.where(first.warned.astype(bool), first.leadtime, 0.0),
    })
    out = tornadoes.merge(summary, left_on='EVENT_ID', right_index=True, how='left')
    out['n_reports_matched'] = out.n_reports_matched.fillna(0).astype(int)
    # Lead-time groups used by the models in models.py (Q3).
    out['LEAD_TIME_BIN'] = lead_time_bin(out.lead_time_min.to_numpy())
    return out


# ---------------------------------------------------------------------------
def main():
    tornadoes = load_tornadoes()
    offices = sorted(tornadoes.WFO.dropna().unique())
    print(f'NOAA tornadoes 2021-2025: {len(tornadoes):,} from {len(offices)} forecast offices')
    reports = all_reports(offices)
    print(f'Cow tornado reports: {len(reports):,}')

    result = match(tornadoes, reports)
    keep = ['EVENT_ID', 'EPISODE_ID', 'YEAR', 'MONTH_NAME', 'HOUR', 'STATE', 'WFO', 'TOR_F_SCALE',
            'TOR_LENGTH', 'TOR_WIDTH', 'INJURIES_DIRECT', 'DEATHS_DIRECT', 'CASUALTIES',
            'n_reports_matched', 'warned', 'lead_time_min', 'LEAD_TIME_BIN']
    result[keep].to_csv(OUT, index=False)

    matched = result.lead_time_min.notna()
    print(f'Matched to a report: {matched.mean():.1%} of tornadoes')
    print(f'Warned, among matched: {result.loc[matched, "warned"].astype(bool).mean():.1%}')
    print('Casualties per tornado by lead-time group (no adjustment yet):')
    print(result.groupby('LEAD_TIME_BIN', observed=True).CASUALTIES.agg(['size', 'mean', 'sum']))
    print(f'Saved {OUT}')


if __name__ == '__main__':
    main()
