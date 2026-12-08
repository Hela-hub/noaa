"""Numbers, figures and tables for the Problem Definition report.

How to run (from the project root, inside the virtual environment):
    python problem_definition.py

What it does, step by step:
    1. Reads the NOAA event-details CSV files in data/.
    2. Keeps only the estimation years 2021-2025. 2026 is the out-of-sample
       hold-out: we only count how many rows it has and never look at it.
    3. Prints every number used in the report, next to its section.
    4. Saves figures (PNG) and LaTeX tables you can paste into Overleaf.

Libraries used: pandas (tables), numpy (maths), matplotlib (plots).
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')            # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Make src/ importable even if `pip install -e .` did not stick (common on macOS).
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent / 'src'))
from noaa_storm.core import STATES, damage_usd

DATA = Path('data')
OUT = Path('outputs/problem_definition')
FIRST_YEAR, LAST_YEAR = 2021, 2025   # estimation sample
HOLDOUT_YEAR = 2026                  # out of sample, untouched

# Only the columns we need from the 51 in each file.
COLUMNS = ['YEAR', 'MONTH_NAME', 'STATE', 'EVENT_TYPE', 'EPISODE_ID', 'EVENT_ID', 'DAMAGE_PROPERTY']
MONTH_NUMBER = {name: i for i, name in enumerate(
    ['January', 'February', 'March', 'April', 'May', 'June', 'July',
     'August', 'September', 'October', 'November', 'December'], start=1)}


# ---------------------------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------------------------
def load_data(folder=DATA):
    """Read every details file and return one table with all rows."""
    files = sorted(Path(folder).glob('StormEvents_details*.csv'))
    if not files:
        raise FileNotFoundError(f'No StormEvents_details CSV files in {folder}/')
    table = pd.concat([pd.read_csv(f, usecols=COLUMNS, low_memory=False) for f in files],
                      ignore_index=True)

    # Each event must appear once. A duplicate means two releases of the same
    # year are in data/ (for example the August and November 2025 files).
    if table.EVENT_ID.duplicated().any():
        raise ValueError('Duplicate EVENT_ID: keep only one release per year in data/')

    table['MONTH'] = table.MONTH_NAME.map(MONTH_NUMBER)
    # "5.00K" -> 5000.0. Blank stays NaN (missing), it is NOT set to zero.
    table['damage'] = table.DAMAGE_PROPERTY.map(damage_usd)
    return table, files


# ---------------------------------------------------------------------------
# 2. Small helpers
# ---------------------------------------------------------------------------
numbers = []   # every reported number ends up here and in report_numbers.csv


def report(section, name, value):
    """Print a number and remember it for report_numbers.csv."""
    numbers.append({'section': section, 'quantity': name, 'value': value})
    print(f'[{section}] {name}: {value}')


def pct(x):
    """Share -> percentage with one decimal."""
    return round(100 * x, 1)


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def save_latex(table, name, caption):
    """Write a table as a LaTeX tabular (needs \\usepackage{booktabs})."""
    table.to_csv(OUT / f'{name}.csv')
    # Nicer numbers: counts and USD with thousand separators, shares with 1 decimal.
    pretty = table.copy()
    for column in pretty.columns:
        if column in ('Records', 'Median positive (USD)'):
            pretty[column] = pretty[column].map('{:,.0f}'.format)
        else:
            pretty[column] = pretty[column].map('{:.1f}'.format)
    pretty.index.name = None
    # escape=True turns % into \% so LaTeX does not read it as a comment.
    latex = pretty.to_latex(caption=caption, label=f'tab:{name}', position='h', escape=True,
                            column_format='l' + 'r' * len(pretty.columns))
    (OUT / f'{name}.tex').write_text(latex)


# ---------------------------------------------------------------------------
# 3. Numbers in the report
# ---------------------------------------------------------------------------
def report_numbers(all_rows, files, sample, states):
    """sample = all areas 2021-2025; states = the 50 states 2021-2025."""
    # 1.2 Size
    report('1.2', 'details files', len(files))
    report('1.2', 'size of the files (MiB)', round(sum(f.stat().st_size for f in files) / 2**20, 1))
    report('1.2', 'rows in all files', len(all_rows))
    report('1.2', 'rows 2021-2025 (all areas)', len(sample))
    holdout = all_rows[all_rows.YEAR == HOLDOUT_YEAR]
    report('1.2', 'rows 2026 hold-out (counted only)', len(holdout))
    report('1.2', 'months in 2026 file', sorted(holdout.MONTH.unique().tolist()))

    # 1.3 One row is not one independent observation
    report('1.3', 'distinct events', sample.EVENT_ID.nunique())
    episode_size = sample.groupby(['YEAR', 'EPISODE_ID']).size()
    report('1.3', 'distinct episodes', len(episode_size))
    report('1.3', 'events in episodes with 2+ events (%)',
           pct(episode_size[episode_size > 1].sum() / len(sample)))

    # 1.4 Variables: where the damage is
    report('1.4', '50-state records', len(states))
    by_state = states.groupby('STATE').damage.sum().sort_values(ascending=False)
    for state in by_state.index[:3]:
        report('1.4', f'damage {state} (USD bn)', round(by_state[state] / 1e9, 2))
    hurricanes = states[states.EVENT_TYPE.str.contains('Hurricane')]
    report('1.4', 'hurricane records', len(hurricanes))
    report('1.4', 'hurricane damage (USD bn)', round(hurricanes.damage.sum() / 1e9, 2))

    # 1.5 Missing damage
    report('1.5', 'missing damage, all records (%)', pct(sample.damage.isna().mean()))
    missing_by_type = sample.groupby('EVENT_TYPE').damage.apply(lambda d: d.isna().mean())
    for event_type in ['Strong Wind', 'Tornado', 'Hail', 'Flood', 'Flash Flood']:
        report('1.5', f'missing damage, {event_type} (%)', pct(missing_by_type[event_type]))
    missing_by_state = states.groupby('STATE').damage.apply(lambda d: d.isna().mean()).sort_values()
    report('1.5', f'lowest missing: {missing_by_state.index[0]} (%)', pct(missing_by_state.iloc[0]))
    report('1.5', f'highest missing: {missing_by_state.index[-1]} (%)', pct(missing_by_state.iloc[-1]))

    # 1.6 Outliers and heaping (only rows where damage was reported)
    observed = states[states.damage.notna()]
    positive = observed[observed.damage > 0]
    report('1.6', 'median damage (USD)', observed.damage.median())
    largest = observed.loc[observed.damage.idxmax()]
    report('1.6', 'largest record', f'USD {largest.damage / 1e9:.1f} bn, '
                                    f'{largest.STATE}, {largest.EVENT_TYPE}, {largest.YEAR}')
    for state in ['HAWAII', 'COLORADO']:
        d = observed[observed.STATE == state].damage
        report('1.6', f'largest record share of {state} total (%)', pct(d.max() / d.sum()))
    report('1.6', 'median positive damage by year (USD)',
           positive.groupby('YEAR').damage.median().to_dict())
    report('1.6', 'positive damages of exactly 5,000 or 10,000 (%)',
           pct(positive.damage.isin([5000, 10000]).mean()))

    # 1.8 Signal and noise
    top_one_percent = observed.damage.nlargest(int(np.ceil(0.01 * len(observed))))
    report('1.8', 'share of damage in top 1% of records (%)',
           pct(top_one_percent.sum() / observed.damage.sum()))
    report('1.8', 'positive among observed (%)', pct((observed.damage > 0).mean()))

    # 2.2 Predictive unit: state x month
    report('2.2', 'state x month cells', len(STATES) * 12 * (LAST_YEAR - FIRST_YEAR + 1))
    cells = state_month_totals(states)
    report('2.2', 'cells with zero recorded damage (%)', pct((cells == 0).mean()))


def state_month_totals(states):
    """Total observed damage for every state x year x month, zeros included."""
    every_cell = pd.MultiIndex.from_product(
        [sorted(STATES), range(FIRST_YEAR, LAST_YEAR + 1), range(1, 13)],
        names=['STATE', 'YEAR', 'MONTH'])
    totals = states.groupby(['STATE', 'YEAR', 'MONTH']).damage.sum()
    return totals.reindex(every_cell, fill_value=0)   # no event that month = 0


# ---------------------------------------------------------------------------
# 4. Figures
# ---------------------------------------------------------------------------
def figures(states):
    observed = states[states.damage.notna()]
    positive = observed[observed.damage > 0]

    # Fig 1: what Y looks like each year: missing, zero or positive.
    kind = np.select([states.damage.isna(), states.damage == 0], ['Missing', 'Zero'], 'Positive')
    shares = pd.crosstab(states.YEAR, kind, normalize='index')[['Positive', 'Zero', 'Missing']] * 100
    fig, ax = plt.subplots(figsize=(6, 3.5))
    shares.plot.bar(stacked=True, ax=ax, color=['#c0392b', '#bdc3c7', '#34495e'], rot=0)
    ax.set(xlabel='', ylabel='% of records', title='Recorded property damage by year')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    save_figure(fig, 'fig1_outcome_by_year.png')

    # Fig 2: histogram of positive damage on a log scale; spikes = heaping.
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(np.log10(positive.damage), bins=80, color='#34495e')
    ax.set_xticks(range(0, 11))
    ax.set_xticklabels(['1', '10', '100', '1k', '10k', '100k', '1M', '10M', '100M', '1B', '10B'])
    ax.set(xlabel='Property damage (USD, log scale)', ylabel='Records',
           title='Positive damage: heavy tail and heaping at round values')
    save_figure(fig, 'fig2_positive_damage_histogram.png')

    # Fig 3: histogram of the state x month target: many zeros + long tail.
    cells = state_month_totals(states)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(np.log10(1 + cells), bins=60, color='#34495e')
    ax.set(xlabel='log10(1 + monthly state damage, USD)', ylabel='State-months',
           title=f'State x month target: {pct((cells == 0).mean())}% exact zeros')
    save_figure(fig, 'fig3_state_month_histogram.png')

    # Fig 4: missing damage by event type (15 most frequent types).
    top_types = states.EVENT_TYPE.value_counts().index[:15]
    missing = (states[states.EVENT_TYPE.isin(top_types)]
               .groupby('EVENT_TYPE').damage.apply(lambda d: 100 * d.isna().mean()).sort_values())
    fig, ax = plt.subplots(figsize=(6, 4.5))
    missing.plot.barh(ax=ax, color='#34495e')
    ax.set(xlabel='% of records with missing damage', ylabel='',
           title='Missing damage by event type (15 most frequent)')
    save_figure(fig, 'fig4_missing_by_event_type.png')

    # Fig 5: seasonality: number of events and damage by month.
    by_month = states.groupby('MONTH').agg(events=('EVENT_ID', 'size'), damage=('damage', 'sum'))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    by_month.events.plot.bar(ax=ax[0], color='#34495e', rot=0, title='Events by month')
    (by_month.damage / 1e9).plot.bar(ax=ax[1], color='#c0392b', rot=0,
                                     title='Observed damage by month (USD bn)')
    for a in ax:
        a.set_xlabel('Month')
    save_figure(fig, 'fig5_seasonality.png')


# ---------------------------------------------------------------------------
# 5. LaTeX tables
# ---------------------------------------------------------------------------
def summary(group):
    """One row of a summary table for any group of records."""
    observed = group.damage.dropna()
    return pd.Series({
        'Records': len(group),
        'Missing (%)': pct(group.damage.isna().mean()),
        'Positive (%)': pct((observed > 0).mean()),
        'Median positive (USD)': observed[observed > 0].median(),
        'Total (USD bn)': round(observed.sum() / 1e9, 2),
    })


def tables(states):
    by_year = states.groupby('YEAR').apply(summary, include_groups=False)
    save_latex(by_year, 'table1_by_year', 'Recorded property damage by year, 50 states.')

    by_type = states.groupby('EVENT_TYPE').apply(summary, include_groups=False)
    by_type = by_type.sort_values('Total (USD bn)', ascending=False).head(10)
    save_latex(by_type, 'table2_by_event_type', 'The ten event types with the highest damage.')

    by_state = states.groupby('STATE').apply(summary, include_groups=False)
    by_state = by_state.sort_values('Total (USD bn)', ascending=False).head(10)
    save_latex(by_state, 'table3_by_state', 'The ten states with the highest damage.')


# ---------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, files = load_data()

    # Estimation sample only. 2026 stays out of everything below.
    sample = all_rows[all_rows.YEAR.between(FIRST_YEAR, LAST_YEAR)]
    states = sample[sample.STATE.isin(STATES)]

    report_numbers(all_rows, files, sample, states)
    figures(states)
    tables(states)
    pd.DataFrame(numbers).to_csv(OUT / 'report_numbers.csv', index=False)
    print(f'Saved numbers, figures and tables to {OUT}/')


if __name__ == '__main__':
    main()
