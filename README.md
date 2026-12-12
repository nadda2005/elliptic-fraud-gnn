<p align="center">
  <img src="figures/banner.png" alt="Fraud Detection on the Elliptic Bitcoin Graph: one time step of the transaction graph, illicit transactions in red" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/PyTorch%20Geometric-3C2179" alt="PyTorch Geometric">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2F5A3F" alt="MIT license"></a>
</p>

<p align="center">
  <b>Do graph neural networks beat a Random Forest at spotting illicit Bitcoin transactions?</b><br>
  Three GNNs against two graph-free baselines, on real data, under a strict temporal split.
</p>

<p align="center">
  <a href="#-results">Results</a> ·
  <a href="#-what-it-means">What it means</a> ·
  <a href="#-method">Method</a> ·
  <a href="#%EF%B8%8F-run-it">Run it</a>
</p>

<br>

<table align="center">
  <tr>
    <td align="center" width="33%">
      <h1>0.784</h1>
      <b>PR-AUC for the Random Forest</b><br>
      <sub>The model that never sees the graph wins.</sub>
    </td>
    <td align="center" width="33%">
      <h1>1 of 3</h1>
      <b>GNNs beat a graph-free MLP</b><br>
      <sub>Only GraphSAGE. GCN and GAT do worse.</sub>
    </td>
    <td align="center" width="33%">
      <h1>0.82 → 0.03</h1>
      <b>Best F1 before and after t = 43</b><br>
      <sub>Every model fails when fraud changes.</sub>
    </td>
  </tr>
</table>

## 📊 Results

<p align="center">
  <img src="figures/model_ranking.png" alt="Models ranked by PR-AUC" width="92%">
</p>

The test set is time steps 35–49: 16,670 labelled transactions, 1,083 of them illicit (6.5%). Illicit is the positive class, and every number is the mean ± std over 3 seeds. PR-AUC is the main metric, because with so few illicit transactions ROC-AUC looks high for every model.

| Model | Graph | **PR-AUC** | F1 | Precision | Recall | ROC-AUC |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| **Random Forest** | — | **0.784** ± 0.004 | **0.728** ± 0.016 | 0.723 ± 0.033 | **0.733** ± 0.001 | **0.913** ± 0.007 |
| **GraphSAGE** | ✓ | 0.663 ± 0.011 | 0.646 ± 0.013 | **0.809** ± 0.012 | 0.538 ± 0.023 | 0.904 ± 0.006 |
| MLP | — | 0.565 ± 0.040 | 0.610 ± 0.020 | 0.633 ± 0.027 | 0.590 ± 0.013 | 0.894 ± 0.002 |
| GCN | ✓ | 0.479 ± 0.010 | 0.489 ± 0.013 | 0.645 ± 0.003 | 0.395 ± 0.019 | 0.847 ± 0.003 |
| GAT | ✓ | 0.412 ± 0.054 | 0.407 ± 0.026 | 0.297 ± 0.029 | 0.649 ± 0.018 | 0.878 ± 0.001 |

### Every model breaks down after time step 43

<p align="center">
  <img src="figures/f1_per_timestep.png" alt="F1 per test time step for the five models" width="92%">
</p>

Around time step 43 a dark market shut down, and illicit activity after it looks like nothing in the training data. The mean F1 of the best model falls from **0.819** (t = 35–42) to **0.025** (t = 43–49), and the other four fall the same way.

## 💡 What it means

**1. The graph is not the main source of signal.** The Random Forest beats the best GNN by 0.12 PR-AUC, about ten standard deviations. This matches the original Elliptic paper (Weber et al., 2019). One reason: 72 of the 165 features are already aggregated over each node's neighbours, so the features carry much of what the edges could add.

**2. How a GNN uses the graph matters more than whether it does.** GraphSAGE keeps a node's own features apart from its neighbourhood, and it is the only GNN that beats the MLP (+0.098 PR-AUC). GCN averages each node with its mostly licit neighbours and dilutes the rare illicit signal (lowest recall, 0.395). GAT is the least stable model across seeds.

**3. A tuned threshold can backfire under drift.** Tuning the threshold on validation helped GraphSAGE and GAT, but lowered the Random Forest's F1 from 0.808 to 0.728. The validation set comes from the training period, so the threshold fits the past, not the future.

**4. No architecture survives a new kind of fraud.** After t = 43, graph and graph-free models fail alike. Catching new fraud patterns takes retraining or drift detection, not a different model.

The full analysis is at the end of [the notebook](fraud_gnn.ipynb).

## 🔬 Method

<p align="center">
  <img src="figures/transactions_per_timestep.png" alt="Labelled transactions per time step, with the train/test split" width="92%">
</p>

| | |
|:--|:--|
| **Data** | The [Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set): 203,769 transactions, 234,355 payment flows, 165 features each. 46,564 are labelled, 9.8% of them illicit. |
| **Split** | Temporal: train on time steps 1–34, test on 35–49, so no model ever sees the future. 20% of the training period is held out for validation, differently for each seed. |
| **Models** | Random Forest (200 trees); 2-layer MLP; 2-layer GCN, GraphSAGE and GAT, 64 hidden units. The MLP and the GNNs share one training loop, so the graph is the only difference. |
| **Training** | Adam (lr 0.005, weight decay 5e-4), cross-entropy weighted for the imbalance, up to 200 epochs with early stopping. The epoch with the best validation PR-AUC is kept. |
| **Threshold** | For each model, the one that maximises F1 on validation. F1 at 0.5 is in `results.csv` too. |
| **Seeds** | 0, 1 and 2 for every model. |

## ▶️ Run it

```bash
git clone https://github.com/nadda2005/elliptic-fraud-gnn.git
cd elliptic-fraud-gnn
pip install -r requirements.txt
jupyter notebook fraud_gnn.ipynb
```

The notebook downloads the dataset by itself through PyTorch Geometric (into `data/`, which is not part of the repo). It takes about 25–30 minutes on a CPU, and much less on a GPU. On Colab or Kaggle, uncomment the `pip install` line at the top.

<details>
<summary><b>Repository contents</b></summary>
<br>

```
elliptic-fraud-gnn/
├── fraud_gnn.ipynb          # the full experiment, with its outputs and analysis
├── results.csv              # test metrics, mean ± std per model
├── results_per_seed.csv     # every run: model, seed, threshold, metrics, training time
├── figures/                 # the charts in this README
├── scripts/make_banner.py   # draws the banner from the real transaction graph
└── requirements.txt
```
</details>

## ⚠️ Limitations and next steps

- The validation set is random within the training period; a temporal one (the last training time steps) would match the test conditions better.
- Feeding GNN embeddings into the Random Forest was the best setup in Weber et al., and is the natural next experiment.
- The edges are used as directed, as given; an undirected graph may help GCN and GAT.
- 3 seeds give a first estimate of the variance; more seeds would tighten it.

## 📚 References

- M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson and C. E. Leiserson. *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.* KDD Workshop on Anomaly Detection in Finance, 2019. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)
- The dataset is provided by Elliptic and is not included in this repository.

## 📄 License

The code is under the [MIT](LICENSE) license © 2026 Nada.
