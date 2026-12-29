# A Predictive-Prescriptive Framework for Compliance-Aware Time-Window Reallocation in Last-Mile Delivery

Delivery companies promise a time window for each stop, but drivers often depart
from the planned route. This repository predicts, from planning-time
information, when each stop will be reached and how uncertain that time is, and
uses the prediction to reallocate each route's existing window minutes across its
stops, without promising any extra minutes. The allocation is a multiple-choice
knapsack problem, solved exactly.

## Main findings (held-out weeks 26–32, 4,077 routes)

- Drivers follow the planned stop sequence exactly on 23.0% of routes.
- Arrivals are tied to the promised window: their density jumps up at the window
  opening and drops at its closing, so the effect of a new window depends on how
  drivers respond to it.
- Scored on realized arrivals, reallocation raises the on-time rate from the
  observed 78.0% to 90.1% if drivers keep their arrival times, and to
  81.9% if they move fully with the new windows. Which of these is closer to
  practice cannot be learned from observational data.

## Layout

| Path | Content |
|---|---|
| `data/raw` | Planned and actual routes (Konovalenko et al., CC BY 4.0, [doi:10.17632/kkwgfvmtxn.1](https://doi.org/10.17632/kkwgfvmtxn.1)) |
| `data/processed` | Stop and route tables built by the pipeline |
| `src` | Pipeline, models, optimizer, evaluation, figures |
| `results` | Metrics (JSON), tables (CSV) and figures |

## Reproducing the results

```bash
pip install -r requirements.txt
```

Run from `src/`, in this order:

```bash
python data_pipeline.py                # cleaning, features (history from earlier weeks only), split
python run_deviation_modeling.py       # tuning and predictions; several hours on 4 cores
python run_timewindow_evaluation.py    # reallocation, route-level bootstrap and paired tests
python run_timing_analysis.py          # are arrivals tied to the window?
python run_sequence_baseline.py        # bidirectional GRU baseline (JAX)
python run_model_comparison.py         # route-level comparison of the predictive models
python run_ablation_features.py        # history-feature ablation
python run_resequencing_evaluation.py  # supporting analysis of re-sequencing, not in the paper
python make_figures.py
python compile_final_tables.py
```

The modeling and evaluation scripts keep finished parts under `results/cache`,
so an interrupted run resumes where it stopped. Delete that folder after changing
the data or the code. Add `--smoke` to any modeling script
for a quick end-to-end check.
