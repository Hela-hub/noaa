# Data

NOAA Storm Events **details** CSVs, 2021–2026, from https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/ (source: https://www.ncei.noaa.gov/access/storm-events-database). The CSVs are not committed to Git; only the pinned versions and their checksums are.

## Get exactly the same data

```bash
python fetch_data.py          # downloads the pinned versions into data/ and checks them
python fetch_data.py --check  # verifies data/ without downloading
```

| Year | Pinned file | Role in Model Assurance |
|------|------|------|
| 2021 | StormEvents_details-ftp_v1.0_d2021_c20260323.csv | training only |
| 2022 | StormEvents_details-ftp_v1.0_d2022_c20260625.csv | backtest year |
| 2023 | StormEvents_details-ftp_v1.0_d2023_c20260323.csv | backtest year |
| 2024 | StormEvents_details-ftp_v1.0_d2024_c20260728.csv | backtest year |
| 2025 | StormEvents_details-ftp_v1.0_d2025_c20261119.csv | backtest year |
| 2026 | StormEvents_details-ftp_v1.0_d2026_c20261119.csv | final hold-out (January–August 2026 only) |

- Keep **one version per year** in `data/`. `load_details` stops on duplicate `EVENT_ID`s; `fetch_data.py` moves other versions to `data/old_versions/`.
- `checksums.sha256` holds the SHA-256 of each decompressed CSV, recorded from the files used on 7 Dec 2026. `python fetch_data.py --check` verifies them.
- The releases differ by year (2021–2024 from March–July 2026, 2025–2026 from 19 Nov 2026). Older releases may lack some late-reported events; NOAA may also remove superseded files, in which case update `RELEASE_DATES` and say so in the report.
- NOAA regenerates files and adds late-reported events. Comparing releases: the 2025 file grew by 1.6% of events and 3% of damage between the 19 Aug and 19 Nov 2026 releases; the 2026 file gained 4,061 late events for January–July. Results depend on the release, so cite the filenames above.
- The scripts keep the 50 states only and exclude territories and marine zones.
