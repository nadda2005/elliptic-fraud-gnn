<h1 align="center">Fraud Detection on the Elliptic Bitcoin Graph</h1>

<p align="center">
  <em>Do graph neural networks beat a Random Forest at spotting illicit Bitcoin transactions?<br>
  GCN, GraphSAGE and GAT against two graph-free baselines, under a strict temporal split.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/PyTorch%20Geometric-3C2179" alt="PyTorch Geometric">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2F5A3F" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#-results">Results</a> ·
  <a href="#-what-the-results-say">What the results say</a> ·
  <a href="#-method">Method</a> ·
  <a href="#-run-it">Run it</a>
</p>

---

> **In short:** the graph-free **Random Forest wins** (PR-AUC 0.784). Of the three GNNs, only **GraphSAGE** beats a graph-free MLP. And **every model fails** once fraud changes after a dark-market shutdown at time step 43.

## 📊 Results

Test set = time steps 35–49 (16,670 labelled transactions, 1,083 illicit). Illicit is the positive class. Mean ± std over 3 seeds.

| Model | Uses the graph | **PR-AUC** | F1 | Precision | Recall | ROC-AUC |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| 🥇 **Random Forest** | ✗ | **0.784 ± 0.004** | **0.728 ± 0.016** | 0.723 ± 0.033 | **0.733 ± 0.001** | **0.913 ± 0.007** |
| 🥈 **GraphSAGE** | ✓ | 0.663 ± 0.011 | 0.646 ± 0.013 | **0.809 ± 0.012** | 0.538 ± 0.023 | 0.904 ± 0.006 |
| MLP | ✗ | 0.565 ± 0.040 | 0.610 ± 0.020 | 0.633 ± 0.027 | 0.590 ± 0.013 | 0.894 ± 0.002 |
| GCN | ✓ | 0.479 ± 0.010 | 0.489 ± 0.013 | 0.645 ± 0.003 | 0.395 ± 0.019 | 0.847 ± 0.003 |
| GAT | ✓ | 0.412 ± 0.054 | 0.407 ± 0.026 | 0.297 ± 0.029 | 0.649 ± 0.018 | 0.878 ± 0.001 |

PR-AUC is the main metric: with only 6.5% illicit transactions in the test set, ROC-AUC looks high for every model and hides the differences.

<p align="center">
  <img src="figures/test_metrics.png" alt="Test metrics for the five models" width="90%">
</p>

### Every model breaks down after time step 43

<p align="center">
  <img src="figures/f1_per_timestep.png" alt="F1 per test time step" width="90%">
</p>

| Model | F1, t = 35–42 | F1, t = 43–49 |
|:--|:-:|:-:|
| Random Forest | 0.819 | 0.025 |
| GraphSAGE | 0.692 | 0.011 |
| MLP | 0.632 | 0.063 |
| GCN | 0.534 | 0.001 |
| GAT | 0.487 | 0.035 |

## 💡 What the results say

1. **The graph is not the main source of signal.** The Random Forest, which never sees an edge, beats every GNN by about ten standard deviations. This matches the original Elliptic paper (Weber et al., 2019). One reason: 72 of the 165 features are already aggregated over each node's neighbours, so the features carry much of the graph's information.
2. **How a GNN uses the graph matters more than whether it does.** GraphSAGE keeps a node's own features separate from its neighbourhood and beats the MLP (PR-AUC +0.098). GCN averages each node with its mostly licit neighbours, which dilutes the rare illicit signal (lowest recall, 0.395). GAT is the least stable model across seeds.
3. **A tuned threshold can backfire under drift.** Tuning the threshold on validation helped GraphSAGE and GAT, but lowered the Random Forest's F1 from 0.808 to 0.728. The validation set comes from the training period, so the tuned threshold fits the past, not the future.
4. **No model survives a change in fraud behaviour.** After the dark-market shutdown, F1 falls to almost zero for all five models. Detecting a new kind of fraud needs retraining or drift detection, not a different architecture.

The full analysis is at the end of [the notebook](fraud_gnn.ipynb).

## 🔬 Method

<p align="center">
  <img src="figures/transactions_per_timestep.png" alt="Labelled transactions per time step" width="90%">
</p>

- **Data:** the [Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set): 203,769 transactions (nodes), 234,355 payment flows (edges) and 165 features per transaction. 46,564 transactions are labelled, 9.8% of them illicit.
- **Temporal split:** train on time steps 1–34 and test on 35–49, so no model ever sees the future. 20% of the training period is held out for validation, with a different split for each seed.
- **Models:** a Random Forest (200 trees), a 2-layer MLP, and 2-layer GCN, GraphSAGE and GAT with 64 hidden units. The MLP and the GNNs share one training loop, so the only difference between them is the graph.
- **Training:** Adam (lr 0.005, weight decay 5e-4), cross-entropy weighted for the class imbalance, up to 200 epochs with early stopping. The epoch with the best **validation PR-AUC** is kept.
- **Threshold:** for every model, the threshold that maximises F1 on validation. `F1@0.5` is reported too, in `results.csv`.
- **Seeds:** 0, 1 and 2 for every model.

## ▶️ Run it

```bash
git clone https://github.com/nadda2005/elliptic-fraud-gnn.git
cd elliptic-fraud-gnn
pip install -r requirements.txt
jupyter notebook fraud_gnn.ipynb
```

The notebook downloads the dataset by itself through PyTorch Geometric the first time it runs (into `data/`, which is not part of the repo). On a CPU the whole notebook takes about 25–30 minutes, and much less on a GPU. On Colab or Kaggle, uncomment the `pip install` line at the top.

<details>
<summary><b>Repository contents</b></summary>
<br>

```
elliptic-fraud-gnn/
├── fraud_gnn.ipynb          # the full experiment, with its outputs and analysis
├── results.csv              # test metrics, mean ± std per model
├── results_per_seed.csv     # every run: model, seed, threshold, metrics, training time
├── figures/                 # the plots in this README
└── requirements.txt
```
</details>

## ⚠️ Limitations and next steps

- The validation set is random within the training period; a temporal one (the last training time steps) would match the test conditions better.
- Combining GNN embeddings with the Random Forest was the best setup in Weber et al., and is the natural next experiment.
- The edges are used as directed, as given; an undirected graph may help GCN and GAT.
- 3 seeds give a first estimate of the variance; more seeds would tighten it.

## 📚 References

- M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson and C. E. Leiserson. *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.* KDD Workshop on Anomaly Detection in Finance, 2019. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)
- The dataset is provided by Elliptic and is not included in this repository.

## 📄 License

The code is under the [MIT](LICENSE) license © 2026 Nada.
