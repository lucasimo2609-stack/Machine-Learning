# 🤖 Machine Learning Algorithms — Google Colab Notebooks

This repository contains hands-on implementations of classic Machine Learning algorithms, written from scratch in Python and designed to run on **Google Colab**.  
Each notebook includes step-by-step explanations, visualisations, and a comparison with scikit-learn.

---

## 📁 Repository Structure

```
├── knn_synthetic.ipynb       # K-Nearest Neighbours on a synthetic dataset
├── kmeans_iris_colab.ipynb   # K-Means Clustering on the Iris dataset
├── Iris.csv                  # Iris dataset (required for kmeans_iris_colab.ipynb)
└── README.md
```

---

## 📓 Notebooks

### 1. K-Nearest Neighbours (KNN) — `knn_synthetic.ipynb`

An implementation of the **K-Nearest Neighbours** classification algorithm applied to a **synthetic 3D dataset** generated with `make_blobs` from scikit-learn.

**What the notebook covers:**
- Theory: distance measures and the role of K
- Synthetic 3D dataset generation and interactive 3D visualisation
- Preprocessing: train/test split and normalisation
- KNN implemented from scratch
- Comparison with scikit-learn's `KNeighborsClassifier`
- Choosing K with a validation curve
- Evaluation: accuracy, confusion matrix, classification report

**Dataset:** Generated at runtime — no external file required.

**How to run:**
1. Open `knn_synthetic.ipynb` in Google Colab
2. Run all cells — no setup needed

---

### 2. K-Means Clustering — `kmeans_iris_colab.ipynb`

An implementation of the **K-Means clustering** algorithm applied to the classic **Iris dataset**, loaded directly from Google Drive.

**What the notebook covers:**

#### Algorithm
K-Means partitions data into **K clusters** by iterating two steps:
1. **Assignment** — each point is assigned to the nearest centroid (Euclidean distance)
2. **Update** — each centroid is moved to the mean of its assigned points

The loop repeats until centroids no longer move (convergence).

The notebook uses **K-Means++ initialisation**: instead of placing centroids randomly, the first centroid is chosen at random and each subsequent one is sampled with probability proportional to the squared distance from the nearest existing centroid. This significantly reduces the risk of poor local minima.

#### Finding the optimal K
Two methods are used together to choose K:

- **Elbow Method** — plots inertia (Within-Cluster Sum of Squares) vs K. Inertia always decreases as K grows, so we look for the point of diminishing returns — the "elbow" — where adding more clusters stops being meaningful.

- **Silhouette Score** — for each point *i*, the coefficient is computed as:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i),\ b(i))}$$

  where **a(i)** is the mean distance to points in the same cluster (cohesion) and **b(i)** is the mean distance to points in the nearest other cluster (separation). The score ranges from −1 to +1:

  | Value | Interpretation |
  |---|---|
  | close to **+1** | point is well inside its cluster → ideal |
  | close to **0** | point lies on the boundary → ambiguous |
  | close to **−1** | point would fit better in another cluster → misassigned |

  Unlike inertia, the average silhouette score does not always improve with K, making it a reliable indicator for the optimal number of clusters.

#### Silhouette Plot
Beyond the average score, the **silhouette plot** shows the internal structure of each cluster:
- Each bar represents one point, sorted by its coefficient
- A wide, smooth block → compact and well-separated cluster
- Bars below zero → likely misassigned points
- The red dashed line marks the overall average: clusters that do not reach it are weaker than average

In the Iris dataset, *Setosa* is perfectly separable and produces a near-ideal block, while *Versicolor* and *Virginica* overlap in feature space, resulting in lower and more irregular silhouette values.

#### Further contents
- PCA 2D projection for cluster visualisation
- Step-by-step animation of the algorithm
- Label alignment via the Hungarian algorithm for evaluation
- Comparison with scikit-learn's `KMeans`
- Metrics: Adjusted Rand Index, confusion matrix, classification report

**Dataset:** `Iris.csv` — **download it from this repository** and upload it to your Google Drive before running the notebook.

**How to run:**
1. Download `Iris.csv` from this repository
2. Upload it to your Google Drive (e.g. `MyDrive/Iris.csv`)
3. Open `kmeans_iris_colab.ipynb` in Google Colab
4. Update the path in the notebook:
   ```python
   IRIS_PATH = '/content/drive/MyDrive/Iris.csv'  # ← adjust if needed
   ```
5. Run all cells

---

## 🛠️ Requirements

All dependencies are available by default in Google Colab:

| Library | Version |
|---|---|
| Python | ≥ 3.8 |
| NumPy | ≥ 1.21 |
| Pandas | ≥ 1.3 |
| Matplotlib | ≥ 3.4 |
| Seaborn | ≥ 0.11 |
| scikit-learn | ≥ 1.0 |
| SciPy | ≥ 1.7 |

No `pip install` needed — just open and run on Colab.

---

## 📌 Notes

- All algorithms are implemented **from scratch** using only NumPy, then validated against scikit-learn.
- Notebooks are self-contained: each one can be run independently.
- Random seeds are fixed for reproducibility.
