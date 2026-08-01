import os
from pathlib import Path
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
import joblib


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_data.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("loading health data ......")
df = pd.read_csv(DATA_PATH)

feature_names = ['age_years', 'bmi', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc']
X = df[feature_names] 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


K_range = range(2, 8)
wcss = []
kmeans_sil_scores = []

print("\n" + "="*60)
print(" EVALUATING CLUSTERING MODELS (K-Means)")
print("="*60)

for k in K_range:

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    km_labels = kmeans.fit_predict(X_scaled)
    wcss.append(kmeans.inertia_)
    km_score = silhouette_score(X_scaled, km_labels, sample_size=10000, random_state=42)
    kmeans_sil_scores.append(km_score)

    

    print(f"K={k} | K-Means Silhouette: {km_score:.4f}")


fig, ax = plt.subplots(1, 2, figsize=(14, 5))


ax[0].plot(K_range, wcss, 'bo-', linewidth=2, markersize=8)
ax[0].set_title('Elbow Method (WCSS vs K)')
ax[0].set_xlabel('Number of Clusters (K)')
ax[0].set_ylabel('WCSS')
ax[0].grid(True)


ax[1].plot(K_range, kmeans_sil_scores, 'ro-', label='K-Means', linewidth=2, markersize=8)
ax[1].set_title('Silhouette Score vs K')
ax[1].set_xlabel('Number of Clusters (K)')
ax[1].set_ylabel('Silhouette Score')
ax[1].legend()
ax[1].grid(True)

plt.tight_layout()
eval_plot_path = MODELS_DIR / 'k_evaluation.png'
plt.savefig(eval_plot_path)
print(f"\nEvaluation plot saved to '{eval_plot_path}'")

OPTIMAL_K = 3
print(f"\nFitting Final K-Means Model with K={OPTIMAL_K}...")

final_model = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
cluster_labels = final_model.fit_predict(X_scaled)


db_index = davies_bouldin_score(X_scaled, cluster_labels)
sil_final = silhouette_score(X_scaled, cluster_labels, sample_size=10000, random_state=42)
print(f"--> Final K_means Silhouette Score: {sil_final:.4f}")
print(f"--> Final Davies-Bouldin Index (Lower is Better): {db_index:.4f}")

df["Health_Cluster"] = cluster_labels


print("\n" + "="*60)
print(" PATIENT HEALTH CLUSTER PROFILES (MEAN VALUES)")
print("="*60)
profile = df.groupby('Health_Cluster')[feature_names].mean()
print(profile)


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=cluster_labels, palette='Set2', s=70, alpha=0.8)
plt.title(f'Patient Health Clusters (PCA 2D Projection - K_means K={OPTIMAL_K})')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Health Cluster')

pca_plot_path = MODELS_DIR / 'patient_clusters_pca.png'
plt.savefig(pca_plot_path)
print(f"\nCluster PCA plot saved to '{pca_plot_path}'")


joblib.dump(final_model, MODELS_DIR / 'K_mean_model.pkl')
joblib.dump(scaler, MODELS_DIR / 'kmeans_scaler.pkl') 
print("Model and Scaler successfully saved!")