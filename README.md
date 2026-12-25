# GridFusion-GRL

Reproduction files for *Transformer-based smart grid electricity data governance with multi-source data fusion and energy optimization*.

This repository evaluates a two-channel QMT encoder, topology-aware graph attention (T-GAT) and forecast-guided soft actor-critic (PG-SAC) with a common battery simulator. It includes the 19-model network inventory, a 62-day study on seven load buses of feeder 14, an independent audit of held-out outputs, and fitted CPU checkpoints.

## Quick start

Use Linux, Python 3.12 and a fresh virtual environment. Run all commands at the root containing this README. The commands below install CPU PyTorch and pinned dependencies. Installation requires internet access. Subsequent verification uses the included data and checkpoints offline.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    sha256sum --check --quiet SHA256SUMS
    bash run.sh verify
    bash run.sh replay
    bash run.sh figures

Check the archive hashes before any regeneration. The verification step runs unit tests, audits 13,248 half-hourly dispatch records, checks the predictions against their time-indexed targets, and rebuilds the summaries, ridge predictions and numerical LaTeX tables. The replay step additionally reloads all 20 forecast checkpoints and 15 actor checkpoints. The figures command regenerates the four numerical plots. Do not disable Python assertions. Calculated files can change after rerunning the code, especially PDF metadata, solver times, and numerical output across software platforms.

## Train from the supplied derived inputs

Use a fresh copy. The training command expects an absent results directory and writes new files into it.

    mv results results_backup
    bash run.sh train
    bash run.sh replay
    bash run.sh figures

The full run fits all forecast variants, computes the deterministic benchmarks and random masking trials, fits three families of policies, and solves the rolling MPC comparisons. It finishes by verifying the trajectories and generating tables. A fresh refit can differ between processors and numerical libraries. Use the saved predictions and step records for direct numerical checks.

## Rebuild derived inputs from CSIRO

This step is optional for running the experiments. Use curl and mdbtools with mdb-export on PATH. Allow approximately 1 GB for the upstream files. In a fresh copy run

    cp audit/source_manifest.csv expected.csv
    python tools/csiro.py raw
    diff expected.csv audit/source_manifest.csv

The script retrieves the collection index and downloads the 19 Sincal databases and the feeder 14 example archive. The manifest records file IDs, sizes and SHA-256 hashes. The complete source databases are not bundled. If a cached index has expired, fetch the index again in a new raw directory. Access to the provider is required for this step only.

The preprocessing joins each paired Load and Solar profile suffix 59–65 to its Sincal load element and terminal bus 16–22. The second input column is active power in kW. Timestamps use elapsed seconds from zero, with 1,800 s spacing. A negative signed load denotes a surplus. We use the signed load directly as net power. The gross-load reconstruction adds the paired solar series and is conditional on that interpretation. Do not subtract solar a second time. No individual SGSC records or inferred customer identities are needed.

## Code and configuration

| File | Purpose |
|---|---|
| config/forecast.json, config/control.json | Time split, training settings, random seeds, battery ratings, tariff and episode length |
| src/forecast.py | Data windows, QMT, graph construction, T-GAT, readout, three ablations, forecast training and validation |
| src/control.py | Signed action, physical and terminal projection, daily environment, idle and tariff rules, SAC, PG-SAC and Ridge-SAC |
| src/mpc.py | Receding-horizon model with exclusive charge/discharge and a quadratic exceedance penalty |
| tools/csiro.py | Source manifest, device inventory, time alignment, bus joins and graph edge extraction |
| tools/benchmarks.py | Last-value, previous-day and validation-selected ridge forecasts, pooled and endpoint errors |
| tools/stress.py | Nested test masks, causal carry-forward and model-based recovery |
| tools/replay.py | Check fitted models against saved forecast vectors, graph states and test policy requests |
| tools/verify.py | Recompute timing, energy ledgers, operating costs, solver checks, daily and seed aggregates |
| tools/summary.py, tools/plots.py | Numerical Tables 1, 2, 4–10 and Figures 4–7. Table 3 describes fixed design settings. |
| tests/test_flows.py | Battery, boundary, terminal infeasibility and conservation tests |

For individual Python entry points, first run the following from the repository root.

    export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    python tools/stress.py
    python tools/summary.py

The JSON files describe the published run. Changing the study design also requires adapting fixed window lengths, split checks, comparators and bounds in the audit scripts. Training uses a frozen graph state for all neural controllers. Ridge-SAC replaces only the explicit forecast and projection inputs. SAC zeroes the actor forecast vector but retains the common projection.

## Evaluation records

- **audit/** contains extracted inputs and their provenance. The original model identifiers are preserved. A closed-pair count refers to active devices with two active terminals.
- **results/forecast*.npz** stores origin indices, target vectors, previous-day values, model forecasts, graph states and validation histories. The base run is labeled compact internally. Each forecast spans 24 half-hour intervals. The 601 test origins run from 2352 through 2952. The deterministic ridge file contains the fitted penalty and forecast matrix.
- **results/weights*.pt** stores neural prediction state dictionaries. The actor and learning files use index 0 for SAC, 1 for PG-SAC and 2 for Ridge-SAC. The final index is the training seed. Learning files contain all 180 episodes for each policy.
- **results/benchmarks.csv** and **results/stress.csv** preserve errors by method, seed and masking rate. The mask generator uses seed 130 plus the forecast seed and a common array at all thresholds.
- **results/*.csv.gz** in the results directory contains 23 half-hour trajectory files, each with 12 days of 48 intervals. A positive request denotes discharge. All physical flow columns are in kW, SOC is fractional, price is AUD/kWh and interval bill and wear are in AUD. Stage cost is dimensionless. Each day starts and ends at 0.5 SOC.
- **results/solver.csv** is ordered by forecast seed, day and step. **results/ridge_solver.csv** covers the deterministic ridge run. Both include solve status, incumbent count, relative gap solver time in seconds and the raw first action before bounding it to the interval from -1 to 1. The dispatch logs contain bounded requests and executed powers after projection.
- **results/daily.csv**, **seed.csv** and **maxima.csv** contain daily energy flows, seed means and maximum residuals. Energy columns are in kWh/day. PV utilization uses total surplus spilled divided by available PV over the same test period. For the saved run every controller has the same 6,772.97 kWh/day of direct PV use. Seed repetitions share the same test days.

## Data attribution

Adam Berry, Lyle Collins, Erin Oliver and Cristian Perfumo (2015), [Representative Australian Electricity Feeders with load and solar generation profiles](https://doi.org/10.4225/08/5631B1DF6F1A0), CSIRO v1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived material includes inventories, table joins, aligned profile columns, derived demand, graph features and experimental outputs. CSIRO does not endorse these interpretations. See the [collection readme](https://data.csiro.au/dap/ws/v2/collections/15331/support/915) and the [technical report](https://data.csiro.au/dap/ws/v2/collections/15331/support/916). The data attribution applies to the underlying data and does not grant a separate software licence.

## Architecture illustrations

Figures 1–3 are conceptual illustrations. The editable SVGs and corresponding vector PDFs are supplied with the article. To regenerate them use Python and Inkscape with Liberation Sans installed.

    mkdir -p diagrams
    (cd diagrams && python ../tools/architecture.py)

The numerical examples and color intensities inside the three architecture diagrams are schematic. They are separate from held-out measurements in Figures 4–7.
