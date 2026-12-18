import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_rand_score

data = load_breast_cancer()
x = data.data
y_true = data.target
print(x)
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)
print(x_scaled)
inertia = []
k_range = range(1,10)
for k in k_range :
    km = KMeans(n_clusters = k,random_state = 42, n_init = 10)
    km.fit(x_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize = (6,4))
plt.plot(k_range,inertia,marker = 'o')
plt.xlabel("Number of clusters(k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.tight_layout()
plt.savefig('Elbow_Method.png',dpi = 150)
plt.show()

kmeans = KMeans(n_clusters = 2, random_state = 42,n_init = 10)
clusters = kmeans.fit_predict(x_scaled)
print("Silhouette Score :",silhouette_score(x_scaled,clusters))
print("Adjusted Rand index :",adjusted_rand_score(y_true,clusters))

pca = PCA(n_components = 2)
x_pca = pca.fit_transform(x_scaled)
centroid_pca = pca.transform(kmeans.cluster_centers_)

plt.figure(figsize = (7,6))
plt.scatter(x_pca[:,0],x_pca[:,1],c = clusters ,cmap = 'coolwarm', alpha = 0.5, 
            edgecolors = 'k', s = 40, label = 'datapoints')
plt.scatter(centroid_pca[:,0],centroid_pca[:,1],c = 'black',marker = 'x' , s = 200,
            label = 'centroids')
plt.xlabel("PCA component 1")
plt.ylabel("PCA component 2")
plt.title("KMeans Clustering algorithm with k = 2 for breast cancer dataset with PCA")
plt.legend()
plt.tight_layout()
plt.savefig("KMeans.png",dpi = 150)
plt.show()