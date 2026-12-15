# TN-SEIR: code and data

Code and data for the paper

> H. Lu, C. Hou, C. González-Tokman, H. F. Lim, V. Angel Torres, and Y. Nazarathy.
> *How Much Time Do Travel Restrictions Buy? A Travel-Network SEIR Model for
> Pacific Island Communities.* Submitted to the *Bulletin of Mathematical Biology*.

TN-SEIR is a stochastic, discrete-time metapopulation SEIR model. Communities
are joined by a country's domestic ferry, air, and road links, international
visitors arrive at the entry points, and travel restrictions close the border,
communities, or links for a window of days. The repository contains the model,
every experiment, the travel networks of Fiji, French Polynesia, and Samoa, and
the scripts that produce every figure and table in the paper and its
supplementary material.

The original TN-SEIR code by Ce Hou, on which the travel networks are based, is
at <https://github.com/DataCody/TN-SEIR>. `experiments/clean_model.py` lists how
the model here differs from it.

## Layout

| Path | Contents |
|---|---|
| `experiments/clean_model.py` | The model (Section 2 of the paper) |
| `experiments/revised.py` | All simulation experiments of Section 5 |
| `experiments/*.py` | Figure, table, and network-measure scripts (below) |
| `data/processed/` | The three travel networks (`fiji.json`, `french_polynesia.json`, `samoa.json`) and community coordinates |
| `data/corrections/` | Census populations used to correct the community sizes, with sources |
| `data/raw/` | Reported COVID-19 cases (WHO) and 2019 monthly international arrivals |
| `results/revision/clean/` | Outputs of `revised.py` behind every number in Section 5 |
| `results/revision/network/` | Network measures behind Section 4 and Supplementary Section S2 |

## Running

Python 3.10 or later, with the packages in `requirements.txt`. With
[uv](https://docs.astral.sh/uv/), no installation is needed, for example:

```sh
cd experiments
uv run --with-requirements ../requirements.txt python revised.py lockdown
```

Every script is run from `experiments/`. Figure and table scripts take an
output directory (default: the current directory).

### Simulations

`python revised.py <experiment> [n_runs]` writes `results/revision/clean/<experiment>.csv`.
Runs are indexed by seed, so results are reproducible.

| Experiment | Paper | Default runs |
|---|---|---|
| `baseline` | Section 5.2, Figure 4 | 50 |
| `lockdown` | Section 5.3, Figure 5, Table 5 | 100 |
| `timebought` | Section 5.4, Figure 6 | 30 |
| `window` | Section 5.5, Figure 7 | 20 |
| `outside` | Section 5.6, Figure 8, Table 6 | 50 |
| `hetero` | Section 5.7 | 50 |
| `sensitivity` | Section 5.8, Table S5 | 20 |
| `disparity` | Supplementary Section S3, Figure S4 | 30 |

All eight take about two hours on one core.

### Figures and tables

| Script | Produces |
|---|---|
| `toy.py` | Figure 1 (illustrative country) |
| `toy_extremes.py` | Figure 2 (line and mesh) |
| `fig_networks.py <ne_dir>` | Figure 3 (networks on maps); needs the Natural Earth 10m land and minor-islands shapefiles, which are not included |
| `figures.py` | Figures 4–8 and S4, from `results/revision/clean/` |
| `outside_table.py <out.tex>` | Table 6 |
| `sensitivity_table.py <out.tex>` | Table S5 |
| `network_measures.py` | Table 2 and Table S4 (writes `results/revision/network/`) |
| `appendix_tables.py` | Tables S1 and S3 |
| `fig_degree.py` | Figure S1 |
| `fig_arrivals.py` | Figure S2 |
| `fig_cases.py` | Figure S3 |
| `arrival_check.py` | The order in which the model reaches each community (Section 6, *Validation*) |

## Data sources

- **Travel networks.** Community populations are from the national censuses of
  Fiji (2017), French Polynesia (2022), and Samoa (2021); see
  `data/corrections/README.txt`. Daily travel volumes are from the published
  timetables and capacities of the domestic air, ferry, and bus operators, at a
  load factor of 0.8, with a stated rule for road travel. Supplementary Section
  S2 of the paper lists every service and link.
- **Reported COVID-19 cases.** World Health Organization COVID-19 dashboard,
  <https://data.who.int>, downloaded 11 November 2026.
- **International arrivals, 2019.** UN Tourism and the Fiji Bureau of Statistics.

## Licence

The code is released under the MIT licence (`LICENSE`). The travel-network data
in `data/processed/` and `data/corrections/` are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (`data/LICENSE.md`). The reported-case
and arrivals data in `data/raw/` remain under the terms of their original
sources.
