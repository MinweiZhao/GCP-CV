# GCP-CV

**Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation**

Accepted to the Main Technical Track of the 41st AAAI Conference on Artificial Intelligence (AAAI-27).

Minwei Zhao¹, Sitao Fang¹, Stephen Law², Guangyu Xiang¹, Dailuo Zhang¹, Yunlei Su¹, Jiawang Du¹, and Cai Wu¹

¹ The Hong Kong University of Science and Technology (Guangzhou)

² The Chinese University of Hong Kong

## Overview

Two spatial validation splits can have similar holdout geometry and raw covariate balance yet expose a graph neural network to different neighborhoods. GCP-CV measures how the features aggregated from neighboring nodes differ between training and held-out nodes. It pairs a split with low graph-context discrepancy with one that has high discrepancy, matching the two on raw covariates and spatial and graph properties. Both splits are fixed before model training. Evaluating the same learners on each split then shows whether their ranking holds across the two settings.

## Citation

```bibtex
@inproceedings{zhao2027gcpcv,
  author    = {Zhao, Minwei and Fang, Sitao and Law, Stephen and Xiang, Guangyu and Zhang, Dailuo and Su, Yunlei and Du, Jiawang and Wu, Cai},
  title     = {Beyond Holdout Geometry: Graph-Context Profiling for Spatial {GNN} Validation},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

Corresponding author: Cai Wu (caiwu@hkust-gz.edu.cn). Lead author: Minwei Zhao (m.zhao@connect.hkust-gz.edu.cn).
