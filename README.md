# C45 · Attention Stability in Graph-Based Intrusion Detection

Research code and experimental results for evaluating neighbour-attention explanations in graph neural network intrusion detection systems (GNN-IDS). The experiments use offline flow features from **CICIoT2023** and **UNSW-NB15**.

[Paper and citation](paper_archive/README.md) · [Results](docs/results/README.md) · [Reproducibility](docs/REPRODUCIBILITY.md)

## Research question

How stable are the model's neighbour-attention explanations when flow features or graph edges change? The evaluation measures detection and explanation stability separately. IA-DGSA-GAT builds the neighbourhood and computes attention from a restricted feature partition. The classifier can use the remaining features. The robustness claims depend on the feature partition and perturbation protocol.

## Results at a glance

Held-out results from the IA-DGSA-GAT study, averaged over seeds 6–10. JS is the study's reported neighbour-attention metric for the explanation-targeted perturbation with graph rebuild. Smaller values indicate more stable attention under that protocol.

| Dataset | GAT macro-F1 | IA-DGSA-GAT macro-F1 | GAT JS | IA-DGSA-GAT JS |
| --- | ---: | ---: | ---: | ---: |
| CICIoT2023 | 0.971 | 0.974 | 0.445 | 1.44 × 10⁻⁹ |
| UNSW-NB15 | 0.749 | 0.806 | 0.593 | 2.43 × 10⁻⁹ |

[Detection metrics and standard deviations](docs/results/iccies_ia/table_detection.csv) · [Attention metrics and standard deviations](docs/results/iccies_ia/table_stability.csv)

Attention stability and faithfulness are distinct properties. See the [deletion-test results](docs/results/iccies_ia/table_faithfulness.csv). These are offline benchmark measurements.

## Verify the archived results

From the repository root, run the following with Python 3.12. The verifier uses the Python standard library and the archived seed records to recompute key table entries.

```bash
python scripts/verify_ia_paper.py --results-only
```

## Repository structure

| Path | Contents |
| --- | --- |
| [src/xai_robustness](src/xai_robustness/) | Data preparation, graph construction, GNNs, and evaluation metrics |
| [configs](configs/) | Data splits, model settings, and experimental protocols |
| [defence_lab](defence_lab/README.md) | Model variants, experiment runners, and seed-level records |
| [docs/results](docs/results/README.md) | Conference-related and thesis experiment tables |
| [paper_archive](paper_archive/README.md) | Reviewed manuscript and citation |
| [tests](tests/) | Automated checks for the research pipeline |

Download the datasets from their providers and follow the [reproducibility guide](docs/REPRODUCIBILITY.md) to prepare the splits and rerun the experiments. See [CITATION.cff](CITATION.cff) for citation metadata.
