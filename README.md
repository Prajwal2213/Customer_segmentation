# Customer Churn Segmentation using Clustering

## 📌 Project Overview

This project analyzes customer data and applies **unsupervised machine learning clustering techniques** to identify groups of customers with similar characteristics.

The notebook performs data preprocessing, feature engineering, categorical encoding, feature standardization, dimensionality reduction, clustering, and model evaluation using multiple clustering algorithms.

The clustering techniques explored are:

- **K-Means**
- **DBSCAN**
- **Agglomerative Clustering**

The resulting clusters are visualized using **t-SNE** and **PCA** to understand the customer segments in a lower-dimensional space.

---

## 🎯 Objectives

The main objectives of this project are:

- Load and preprocess the customer churn dataset.
- Handle missing values.
- Extract useful features from the customer date information.
- Encode categorical variables.
- Standardize the dataset.
- Explore customer distributions through visualizations.
- Apply different clustering algorithms.
- Determine a suitable number of K-Means clusters using the Elbow Method.
- Compare clustering algorithms using:
  - Silhouette Score
  - Davies-Bouldin Index
- Visualize the resulting customer segments using t-SNE and PCA.

---

## 📂 Project Structure

```text
Customer-Churn/
│
├── CustomerChurn.ipynb
├── customer_churn.csv
└── README.md
```

### Files

| File | Description |
|---|---|
| `CustomerChurn.ipynb` | Jupyter Notebook containing the complete data analysis and clustering workflow |
| `customer_churn.csv` | Customer dataset used by the notebook |
| `README.md` | Project documentation |

---

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

### Machine Learning Techniques

- Label Encoding
- StandardScaler
- K-Means Clustering
- DBSCAN
- Agglomerative Clustering
- PCA
- t-SNE

### Evaluation Metrics

- Silhouette Score
- Davies-Bouldin Index

---

## 🔄 Project Workflow

```text
Load Dataset
     ↓
Check Missing Values
     ↓
Remove Null Values
     ↓
Feature Engineering
     ↓
Identify Categorical Variables
     ↓
Encode Categorical Variables
     ↓
Correlation Analysis
     ↓
Standardize Features
     ↓
t-SNE Visualization
     ↓
K-Means Elbow Method
     ↓
K-Means Clustering
     ↓
DBSCAN Clustering
     ↓
Agglomerative Clustering
     ↓
Model Evaluation
     ↓
PCA Visualization
```

---

## 📊 Dataset Loading

The notebook loads the dataset using:

```python
df = pd.read_csv('customer_churn.csv')
```

Therefore, the `customer_churn.csv` file should be placed in the same directory as the notebook before running the project.

---

## 🧹 Data Preprocessing

### Missing Values

The notebook checks every column for missing values and removes rows containing null values:

```python
df = df.dropna()
```

The notebook also prints the dataset size before and after removing missing values.

---

## ⚙️ Feature Engineering

The `Dt_Customer` column is split into three separate features:

- `day`
- `month`
- `year`

The original date column is then removed.

The notebook also removes:

```text
Z_CostContact
Z_Revenue
Dt_Customer
```

These columns are excluded from the clustering data.

---

## 🔤 Categorical Encoding

Categorical columns are identified based on their data type.

The notebook uses `LabelEncoder` from Scikit-learn to convert categorical values into numerical representations.

```python
le = LabelEncoder()
df[col] = le.fit_transform(df[col])
```

This allows the categorical variables to be included in the machine learning algorithms.

---

## 📈 Data Visualization

The notebook generates count plots for the categorical variables using Seaborn.

It also creates a correlation heatmap to examine relationships between numerical features.

> **Note:** The notebook comment says that the heatmap shows correlations greater than `0.8`, while the actual implementation uses `df.corr() > 0.5`.

---

## 📏 Feature Standardization

Before clustering, all features are standardized using `StandardScaler`.

```python
scaler = StandardScaler()
data = scaler.fit_transform(df)
```

Standardization is important because clustering algorithms can be affected by differences in feature scales.

---

## 🔍 t-SNE Visualization

t-SNE is used to project the standardized customer data into two dimensions:

```python
model = TSNE(n_components=2, random_state=0)
tsne_data = model.fit_transform(data)
```

The resulting two-dimensional representation is plotted to visually explore the structure of the customer dataset.

---

# 🤖 Clustering Algorithms

## 1. K-Means Clustering

The notebook first investigates different numbers of clusters using the **Elbow Method**.

K-Means is tested with cluster counts ranging from:

```text
1 to 9
```

The inertia value for each number of clusters is recorded and plotted.

The final K-Means model in the notebook uses:

```python
n_clusters=5
```

The generated cluster labels are stored in:

```text
KMeans_Cluster
```

The K-Means clusters are also visualized using the previously generated t-SNE representation.

---

## 2. DBSCAN

DBSCAN clustering is applied using:

```python
DBSCAN(eps=3, min_samples=5)
```

The generated cluster labels are stored in:

```text
DBSCAN_Cluster
```

DBSCAN can identify clusters based on data density and can also identify points as noise.

---

## 3. Agglomerative Clustering

Hierarchical Agglomerative Clustering is performed with:

```python
AgglomerativeClustering(n_clusters=5)
```

The generated cluster labels are stored in:

```text
Agglo_Cluster
```

---

# 📊 Model Evaluation

The three clustering approaches are compared using two metrics.

### Silhouette Score

The Silhouette Score is calculated using:

```python
silhouette_score(data, labels)
```

A higher Silhouette Score generally indicates better-defined clusters.

### Davies-Bouldin Index

The Davies-Bouldin Index is calculated using:

```python
davies_bouldin_score(data, labels)
```

A lower Davies-Bouldin Index generally indicates better-separated clusters.

The notebook creates a comparison table containing:

| Model | Silhouette Score | Davies-Bouldin Index |
|---|---:|---:|
| KMeans | Calculated in notebook | Calculated in notebook |
| DBSCAN | Calculated in notebook | Calculated in notebook |
| Agglomerative | Calculated in notebook | Calculated in notebook |

The exact values depend on the dataset used when the notebook is executed.

---

# 📉 PCA Visualization

Principal Component Analysis (PCA) is used to reduce the standardized dataset to two dimensions:

```python
pca = PCA(n_components=2)
pca_data = pca.fit_transform(data)
```

The notebook then visualizes the clusters generated by:

- K-Means
- DBSCAN
- Agglomerative Clustering

This provides a visual comparison of the segmentation produced by each algorithm.

---

## 🚀 How to Run the Project

### 1. Clone or download the project

Make sure the following files are available in the same directory:

```text
CustomerChurn.ipynb
customer_churn.csv
```

### 2. Install the required Python packages

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 3. Start Jupyter Notebook

```bash
jupyter notebook
```

### 4. Open the notebook

Open:

```text
CustomerChurn.ipynb
```

### 5. Run the cells

Execute the notebook cells from top to bottom.

---

## 📌 Key Outputs

Running the notebook produces:

- Dataset shape information
- Missing-value information
- Categorical and numerical feature identification
- Categorical variable visualizations
- Correlation heatmap
- t-SNE customer visualization
- K-Means Elbow plot
- K-Means cluster visualization
- DBSCAN cluster labels
- Agglomerative cluster labels
- Clustering model comparison
- PCA-based cluster visualizations

---

## 🔮 Possible Future Improvements

The current notebook focuses on customer segmentation using clustering. Possible extensions include:

- Analyze the characteristics of each cluster.
- Create detailed customer profiles for every segment.
- Investigate the relationship between clusters and the `Response` variable.
- Tune DBSCAN parameters such as `eps` and `min_samples`.
- Experiment with different values of `n_clusters`.
- Compare additional clustering algorithms.
- Build an interactive dashboard for customer segments.
- Develop targeted customer strategies based on the discovered clusters.

---

## 👨‍💻 Project Summary

This project demonstrates an end-to-end **unsupervised machine learning workflow for customer segmentation**. It combines data preprocessing, feature engineering, visualization, dimensionality reduction, multiple clustering algorithms, and quantitative model evaluation.

The notebook can be used as a foundation for understanding customer groups and exploring patterns within customer data.