"""Loads and summarises the raw results of the evolutionary searches (submitted and post-submission versions)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = {'Submitted': ROOT / 'submitted' / 'results', 'Post-submission': ROOT / 'post_submission' / 'results'}
FIGURES_DIR = ROOT / 'figures'

SETS = ['0_noise', '25_noise', '50_noise', '75_noise']
# The result files are named <set>_<ACC_FIT>_<FEAT_FIT>.csv
SEARCHES = {'True_False': 'Accuracy', 'False_True': 'Feature', 'True_True': 'Accuracy and Feature'}
FITNESS = {'Accuracy': 'Acc Fitness', 'Feature': 'Feat Fitness', 'Accuracy and Feature': 'Total Fitness'}

F_CRITICAL = 4.74  # combined 5x2 cv F test: below this, the network's error rate does not differ from the benchmark's
CANVAS = 128 * 128 * 3  # pixels × colour channels of the LRP relevance map
CATEGORIES = ['PRPV Count', 'PRPE Count', 'NRPO Count', 'NRPV Count', 'NRPE Count', 'PRPO Count']


def read_result_file(path):
    """The files repeat the header between runs and separate runs with empty rows."""
    rows, header = [], None
    for line in path.read_text().splitlines():
        cells = line.split(',')
        if cells[0] == 'Seed':
            header = cells
        elif line.strip(','):
            rows.append(dict(zip(header, cells)))
    df = pd.DataFrame(rows).apply(pd.to_numeric)
    # The benchmark is the unpruned network: every layer density is 1
    df['benchmark'] = df[['DC1', 'DC2', 'DC3', 'DFC1']].eq(1).all(axis=1)
    return df


def load_results():
    """All networks of both versions, with the benchmark's fitness alongside each pruned network."""
    frames = []
    for version, folder in VERSIONS.items():
        for noise_set in SETS:
            for key, search in SEARCHES.items():
                df = read_result_file(folder / f'{noise_set}_{key}.csv')
                bench = df[df['benchmark']].iloc[0]
                df = df[~df['benchmark']].copy()
                fitness = FITNESS[search]
                df['benchmark accuracy'] = bench['Acc Fitness']
                df['approved'] = df['F Value'] < F_CRITICAL
                df['improved'] = df[fitness] >= bench[fitness]  # same or better fitness than the benchmark
                df['version'], df['set'], df['search'] = version, noise_set, search
                frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data['canvas covered'] = data[CATEGORIES].sum(axis=1) / CANVAS
    data['correct pixels'] = data[['PRPV Count', 'PRPE Count', 'NRPO Count']].sum(axis=1)
    return data


def table_1(data):
    """Share of networks that pass the F test, and share of those with the same or better fitness than
    the benchmark (Table 1 of the thesis)."""
    def rates(g):
        return pd.Series({'Approved [%]': 100 * g['approved'].mean(),
                          'Improved [%]': 100 * g.loc[g['approved'], 'improved'].mean()})
    table = data.groupby(['set', 'search', 'version'], sort=False)[['approved', 'improved']].apply(rates)
    return table.unstack('version').round(1)


def quadratic_fit(x, y):
    """Coefficients and R² of a quadratic least-squares fit."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    coefs = np.polyfit(x, y, 2)
    residuals = y - np.polyval(coefs, x)
    return coefs, 1 - (residuals ** 2).sum() / ((y - y.mean()) ** 2).sum()


def save_figure(fig, name, dpi=150):
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / f'{name}.png', dpi=dpi, bbox_inches='tight')
