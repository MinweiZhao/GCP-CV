# GCP-CV

**GCP-CV helps you check whether changing which areas you hold out for testing changes which model looks best.** It is a way to evaluate graph neural networks (GNNs) on a map. This repository gives you a Python tool for scoring a split you already use, plus a four-node example you can run without installing any packages.

Companion to *Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation*, accepted to the **AAAI 2027 Main Technical Track**.

<details>
<summary>中文简介</summary>

假设你想用一座城市的街区数据预测房价。你选出一部分街区，把房价留作测试。即使两种划分留出的街区数量差不多、在地图上也一样分散，它们周围的街区仍然可能很不一样。图神经网络会用到邻居的信息，所以换一种同样合理的划分，模型的排名就可能改变。

GCP-CV 的做法是先找出两套在地理分布等条件上接近、但训练区与测试区的邻居特征差异一小一大的划分，再用两套划分评估同一批模型。仓库里的评分工具可以直接检查你已有的划分。给它每个街区的特征、街区之间的连接和每个街区所属的折，它会告诉你训练区和测试区在邻居信息上相差多少。评分时不用提供房价，也不用先训练模型。

</details>

## Why can two similar-looking splits give different results?

Imagine predicting house prices for districts in a city. Each district is a node, and two districts share an edge when they share a border. You know the map and the building ages in every district. To test your model, you set aside the prices in a group of districts and predict them using the prices available in the training districts.

Suppose two ways of choosing the test districts cover the same share of the city and have similar building ages. In one, districts with older buildings tend to border other districts with older buildings, much as they do in the training set. In the other, more of those districts border newer developments. A GNN combines each district's features with those of its neighbors. That second split can therefore give the model a different test, even though the two holdouts look similar on a map.

## How the paper checks a model comparison

1. **Make several plausible splits.** Each test fold holds out several small, geographically separated groups of areas. Many different assignments can meet the same rules for fold size, spread, and contact with the training areas.
2. **Measure what the neighbors add.** Start with each area's features and mix them with its neighbors' features. Repeat once so that information can travel two edges. GCP-CV records how the features change at each step, then measures how differently those changes are distributed across training and test areas.
3. **Choose two splits before fitting any models.** Find a pair that is closely matched on the original features, geography, and train–test contact, but has a small training-to-test difference in neighborhood information on one split and a large difference on the other. Fix both assignments without looking at outcomes such as house prices.
4. **Run the same models on both.** If model A beats model B on both splits, that comparison holds across the two tested settings. If the ranking flips, report both results so readers can see how the choice depends on the split.

[![GCP-CV pipeline from spatial fold construction through context scoring, pair selection, and model evaluation.](assets/pipeline.png)](assets/pipeline.png)

*Figure 2 from the paper. The diagram follows a split from construction through scoring, matching, and model evaluation. Click to enlarge.*

## Try it in under a minute

From the repository root, run the four-node example with Python 3.10 or newer. It uses only the standard library.

```sh
python examples/context_witness.py
```

The training nodes have feature values `[0, 2]`, and so do the test nodes. Their averages match exactly. Now let each node average its value with the mean of its neighbors. In this little graph, the average change in the training group and the average change in the test group differ by **⅓**. This is the example in Proposition 2. Matching the feature values exactly can still leave a difference that appears when you look one edge away.

## Check a split on your own graph

Use the scorer when you already have a graph and have decided which nodes belong to each fold. Save these three arrays in a NumPy archive named `split.npz`. Use the same numbering for nodes in all three arrays.

| Array | Shape | What to put in it |
| --- | --- | --- |
| `X` | `(n_nodes, n_features)` | One row per area, with finite numeric features such as building age or population density |
| `edge_index` | `(2, n_edges)` | One column per connection, giving the two node indices, numbered from zero |
| `fold_ids` | `(n_nodes,)` | One nonnegative integer per area saying which fold it belongs to, with at least two folds |

If those arrays are already in Python, save them with `np.savez("split.npz", X=X, edge_index=edge_index, fold_ids=fold_ids)` using NumPy as `np`. Then run the scorer from the repository root.

```sh
python -m pip install -r requirements.txt
python tools/score_split.py split.npz
```

The tool takes turns treating each fold as the test set and the remaining nodes as the training set. It prints one score per fold and a total called `D_ctx`. To compare two assignments, run it twice with the same graph, features, number of folds, and seed, changing only `fold_ids`. **A higher total means the neighborhood information differs more between training and test areas under that assignment.** To find out whether that affects prediction error or model ranking, fit and evaluate your models on each assignment.

<details>
<summary>How the scorer calculates D_ctx</summary>

The scorer standardizes the input features, projects them onto up to four principal components, and standardizes those coordinates. It takes two steps of a lazy random walk with weight 0.5 and stacks the feature changes from both steps. It compares the training and test distributions with a Gaussian kernel approximated by 256 random Fourier features (seed 27173). Each fold's score is the squared distance between its training and test mean embeddings. Their sum is `D_ctx`. The CLI option `--seed` controls the PCA seed and defaults to 0.

</details>

[![Random-node, spatial-block, and distributed multi-block holdouts, followed by two matched assignments.](assets/holdout-geometries.png)](assets/holdout-geometries.png)

*Figure 1 from the paper. The distributed multi-block example shows how one test fold can cover several small patches spread across the map.*

## Authors

Minwei Zhao¹, Sitao Fang¹, Stephen Law², Guangyu Xiang¹, Dailuo Zhang¹, Yunlei Su¹, Jiawang Du¹, and Cai Wu¹

¹ The Hong Kong University of Science and Technology (Guangzhou)

² The Chinese University of Hong Kong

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
