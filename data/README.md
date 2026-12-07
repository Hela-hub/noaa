Download NOAA Storm Events **details** CSVs for 2021–2025 from https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/ and place them here. Do not commit large datasets to GitHub. The scripts exclude incomplete 2026 and non-state territories.

## Record the data version

NOAA revises these files: the `_cYYYYMMDD` part of each filename is the date the file was last regenerated, and recent years (especially 2025) keep changing as damage estimates are filled in. For reproducibility, write down the exact filenames and download date you used here, for example:

| File | Downloaded |
|------|------------|
| StormEvents_details-ftp_v1.0_d2021_cYYYYMMDD.csv | YYYY-MM-DD |
| ... | ... |
