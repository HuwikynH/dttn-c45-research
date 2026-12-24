# Reproducibility

## Environment

The research pipeline uses Python 3.12. This CPU environment follows the pinned dependencies from the thesis testbed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
python -m pip install -r requirements-thesis-cpu.lock
PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
```

Use [Dockerfile.thesis](../Dockerfile.thesis) for the containerized CPU testbed. Some original training runs used GPU acceleration. The published seed records preserve the observed results from those runs.

## Data acquisition and preparation

- Obtain the 63 merged feature CSVs for [CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) from the Canadian Institute for Cybersecurity. Place the `Merged*.csv` files directly in `data/raw/ciciot2023/`. Archived [pool statistics](results/all_ciciot_20261015_1426/ciciot2023_pool_stats.json) document the input coverage, seed and output hash.
- Obtain the official train and test CSVs for [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) from UNSW. Save them as `data/raw/UNSW_NB15_training-set.csv` and `data/raw/UNSW_NB15_testing-set.csv`. The [experiment configuration](../configs/paper_unsw_v2.yaml) keeps that split and excludes the binary label and identifier from features.

Create the deduplicated CICIoT2023 pools from the repository root. The first is used for the main experiments and the second for scale-up.

```bash
python scripts/build_ciciot_pool.py --input-dir data/raw/ciciot2023 \
  --output data/processed/ciciot2023_pool_50k.csv --per-class 50000 --seed 0
python scripts/build_ciciot_pool.py --input-dir data/raw/ciciot2023 \
  --output data/processed/ciciot2023_pool_250k.csv --per-class 250000 --seed 0
```

Compare the files against the original run's [SHA-256 checksums](DATA.sha256) using `sha256sum -c docs/DATA.sha256`. Changes to input files or preprocessing versions can affect the resulting pools. The dataset providers supply the data and their terms.

## Verify archived results

The following commands use the published evidence without downloading datasets or training models.

```bash
python scripts/verify_ia_paper.py --results-only
sha256sum -c paper_archive/MANUSCRIPT.sha256
```

The results verifier checks seed coverage, cross-round consistency, key values in the detection, robustness, stability and faithfulness tables, and the measured IA invariance criterion. Its full mode also checks the original dataset files and historical source commits from the experiment records. A Git snapshot starts with a new history, so use results-only mode with that snapshot.

## Rerun the research pipeline

For the topology perturbation study on CICIoT2023, the run below uses the [all-files configuration](../configs/paper_ciciot_all_v2.yaml) and saves outputs under `artifacts/`. Use [paper_unsw_v2.yaml](../configs/paper_unsw_v2.yaml) and a different output name for UNSW-NB15.

```bash
MODELS='mlp:mlp:0 sage:sage:0 gat:gat:0 sa-gat-0.5:sa-gat:0.5 dg-gat:dg-gat:0.5 dgsa-gat-0.5:dgsa-gat:0.5' \
  bash scripts/run_paper.sh configs/paper_ciciot_all_v2.yaml reproduced_ciciot

RESULTS_DIR=artifacts/ia_reproduction bash defence_lab/code/run_r12.sh
```

The R12 runner covers the principal IA-DGSA-GAT comparison on both datasets. For other rounds and their relation to the tables, see the [per-seed evidence index](results/iccies_ia/README.md).

To retrain a thesis checkpoint bundle and run the offline robustness testbed:

```bash
python scripts/run_thesis_demo.py prepare --config configs/thesis_demo.yaml \
  --seed 6 --models gat dgsa ia --out artifacts/reproduced_bundle
python scripts/run_thesis_testbed.py --bundle artifacts/reproduced_bundle \
  --out artifacts/reproduced_testbed
```

The offline runner performs evaluation, independent verification, and report generation. The [archived CPU and container comparison](results/thesis_testbed_20261030/reproduction_comparison.json) records the observed differences between those environments.
