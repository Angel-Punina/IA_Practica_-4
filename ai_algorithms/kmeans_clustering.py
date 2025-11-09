from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# 1. Crear datos artificiales
X, _ = make_blobs(n_samples=200, centers=3, random_state=42)

# 2. Entrenar modelo no supervisado
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X)

# 3. Visualizar resultados
plt.figure(figsize=(6,5))
plt.scatter(X[:, 0], X[:, 1], c=kmeans.labels_, cmap="viridis", s=30, alpha=0.8)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c="red", marker="X", s=200)
plt.title("Clustering con KMeans")
plt.xlabel('Feature 0')
plt.ylabel('Feature 1')
plt.show()
