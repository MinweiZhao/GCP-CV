# GCP-CV

**Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation**

Accepted to the Main Technical Track of the 41st AAAI Conference on Artificial Intelligence (AAAI-27).

Minwei Zhao¹, Sitao Fang¹, Stephen Law², Guangyu Xiang¹, Dailuo Zhang¹, Yunlei Su¹, Jiawang Du¹, and Cai Wu¹

¹ The Hong Kong University of Science and Technology (Guangzhou)

² The Chinese University of Hong Kong

Two spatial holdouts can look alike on a map yet expose a graph neural network to different neighborhood features. GCP-CV constructs two fold assignments on the same graph, one with low train–test graph-context discrepancy and one with high discrepancy. It matches them on raw covariates, fold geometry, graph contact, and a relabeling control, then freezes both before any outcomes or predictions are used. Comparing the same models on both splits tests whether their ranking holds.

[![GCP-CV pipeline from spatial fold construction through context profiling, nuisance matching, and evaluation of the frozen pair.](assets/pipeline.png)](assets/pipeline.png)

*Figure 2. GCP-CV constructs spatially admissible assignments, scores their graph context, and selects a matched pair for evaluation. Open the figure for the full-size diagram.*

## Try the four-node example

From the repository root, run the example from Proposition 2 with Python 3.10 or newer. It uses only the standard library.

```sh
python examples/context_witness.py
```

The training and held-out nodes have identical raw feature values. With a lazy-walk weight of ½, their mean one-step propagation increments differ by ⅓. This example uses a linear kernel so the discrepancy can be checked by hand.

## Score your own spatial split

The split scorer measures how much the graph context of held-out nodes differs from the context of training nodes. Save the following arrays in a NumPy archive named `split.npz`. All three must use the same node indices.

| Array | Shape | Contents |
| --- | --- | --- |
| `X` | `(n_nodes, n_features)` | Finite numeric node features |
| `edge_index` | `(2, n_edges)` | Integer pairs of zero-based node indices for an undirected graph |
| `fold_ids` | `(n_nodes,)` | One nonnegative integer fold ID per node, with at least two folds |

```sh
python -m pip install -r requirements.txt
python tools/score_split.py split.npz
```

The scorer projects standardized features onto up to four principal components, takes two lazy random-walk steps, and encodes the resulting increments with 256 random Fourier features. It reports the squared discrepancy for each held-out fold and their sum over the supplied assignment. Outcomes and predictions are unnecessary. To compare two fixed assignments on the same graph, run the scorer once per assignment with the same features, edges, node order, and PCA seed (`--seed`, default 0).

## Validation setting

[![Random-node, spatial-block, and distributed multi-block holdouts, followed by a comparison of two matched splits.](assets/holdout-geometries.png)](assets/holdout-geometries.png)

*Figure 1. The paper studies distributed multi-block holdouts, where a fold contains several geographically separated patches. The spatial constraints can admit multiple assignments.*

## Citation

```bibtex
@inproceedings{zhao2027gcpcv,
  author    = {Zhao, Minwei and Fang, Sitao and Law, Stephen and Xiang, Guangyu and Zhang, Dailuo and Su, Yunlei and Du, Jiawang and Wu, Cai},
  title     = {Beyond Holdout Geometry: Graph-Context Profiling for Spatial {GNN} Validation},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

## Contact

For questions about GCP-CV, contact Minwei Zhao at [m.zhao@connect.hkust-gz.edu.cn](mailto:m.zhao@connect.hkust-gz.edu.cn).

The Python code is available under the [MIT License](LICENSE).
