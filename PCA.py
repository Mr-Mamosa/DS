import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Load Data
iris = load_iris()
X = iris.data
print(X)
y = iris.target
print(y)

# 2. Scaling (Important for PCA)
X_scaled = StandardScaler().fit_transform(X)

# 3. Perform PCA (Reduce 4D to 2D)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 4. Visualize
plt.figure(figsize=(8, 6))
for i, target_name in enumerate(iris.target_names):
    plt.scatter(X_pca[y == i, 0], X_pca[y == i, 1], label=target_name)

plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA of Iris Dataset')
plt.legend()
plt.show()

# Explained Variance
print(f"Variance explained by 2 components: {sum(pca.explained_variance_ratio_)*100:.2f}%")
