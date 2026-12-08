"""Download the exact NOAA Storm Events details files used in this project.

Run from the project root:
    python fetch_data.py            # download missing files into data/
    python fetch_data.py --check    # only verify what is already in data/

The raw CSVs are not committed to Git (NOAA data, 60-75 MB per year). Instead,
this script pins the file versions (the _cYYYYMMDD part) and records SHA-256
checksums in data/checksums.sha256, so anyone can rebuild the same data.

NOAA replaces files when it regenerates them. If a pinned file disappears from
the server, pick the newest version of that year, update RELEASES below, rerun,
and commit the new checksums: results will then change, so say so in the report.
"""
import argparse
import gzip
import hashlib
import re
import shutil
import sys
import ssl
import urllib.request
from pathlib import Path

import certifi

BASE = 'https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/'
# One pinned release per year: the files used for the Model Assurance report (Dec 2026).
RELEASE_DATES = {2021: '20260323', 2022: '20260625', 2023: '20260323', 2024: '20260728',
                 2025: '20261119', 2026: '20261119'}
RELEASES = {year: f'StormEvents_details-ftp_v1.0_d{year}_c{c}.csv' for year, c in RELEASE_DATES.items()}
# Use certifi's certificates: macOS Python often has none (CERTIFICATE_VERIFY_FAILED).
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
DATA = Path('data')
CHECKSUMS = DATA / 'checksums.sha256'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_checksums():
    if not CHECKSUMS.exists():
        return {}
    out = {}
    for line in CHECKSUMS.read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            digest, name = line.split(maxsplit=1)
            out[name.strip()] = digest
    return out


def write_checksums(sums):
    lines = ['# SHA-256 of the decompressed NOAA details CSVs (sha256sum format)']
    lines += [f'{sums[n]}  {n}' for n in sorted(sums)]
    CHECKSUMS.write_text('\n'.join(lines) + '\n')


def other_versions(year, keep):
    pattern = re.compile(rf'StormEvents_details-ftp_v1\.0_d{year}_c\d{{8}}\.csv$')
    return [p for p in DATA.glob(f'StormEvents_details*_d{year}_c*.csv') if pattern.match(p.name) and p.name != keep]


def download(name):
    url = BASE + name + '.gz'
    gz = DATA / (name + '.gz')
    print(f'Downloading {url}')
    with urllib.request.urlopen(url, timeout=300, context=SSL_CONTEXT) as r, open(gz, 'wb') as f:
        shutil.copyfileobj(r, f)
    with gzip.open(gz, 'rb') as src, open(DATA / name, 'wb') as dst:
        shutil.copyfileobj(src, dst)
    gz.unlink()


def main(check_only=False):
    DATA.mkdir(exist_ok=True)
    known = read_checksums()
    ok = True
    for year, name in RELEASES.items():
        path = DATA / name
        stale = other_versions(year, name)
        if stale:
            archive = DATA / 'old_versions'
            archive.mkdir(exist_ok=True)
            for p in stale:
                print(f'{year}: {"found" if check_only else "moving"} other version {p.name} (only one version per year may be in data/; the loader rejects duplicates)')
                if not check_only:
                    p.rename(archive / p.name)
        if not path.exists():
            if check_only:
                print(f'{year}: MISSING {name}')
                ok = False
                continue
            try:
                download(name)
            except Exception as e:  # noqa: BLE001 - report and continue with other years
                print(f'{year}: download failed ({e}). Get {name}.gz manually from {BASE} and put the CSV in data/')
                ok = False
                continue
        digest = sha256(path)
        if name in known and known[name] != digest:
            print(f'{year}: CHECKSUM MISMATCH for {name} (expected {known[name][:12]}..., got {digest[:12]}...)')
            ok = False
        elif name not in known:
            print(f'{year}: {name} ok, new checksum recorded')
            known[name] = digest
        else:
            print(f'{year}: {name} ok')
    if not check_only:
        write_checksums(known)
    return ok


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='verify data/ without downloading or moving files')
    args = parser.parse_args()
    sys.exit(0 if main(args.check) else 1)
