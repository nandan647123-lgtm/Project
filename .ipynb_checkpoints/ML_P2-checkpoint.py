import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

housing_data = fetch_california_housing(as_frame=True)
df = housing_data.frame
correlation_matrix = df.corr()
print("correlation matrix is loaded.", correlation_matrix)
plt.figure(figsize=(15,12))
sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    square=True,
    linewidth=0.5,
    cbar_kws={'shrink': 0.8}
)
plt.title("correlation heatmap of california housing dataset")
plt.tight_layout()
plt.savefig('Heatmap.png', dpi=150)
plt.show()

print("The strongly correlated features pair are: |corr| > 0.5")
for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):
        val = correlation_matrix.iloc[i, j]
        if abs(val) > 0.5:
            print(f"{correlation_matrix.columns[i]}-{correlation_matrix.columns[j]}:{val:.2f}")

subset_cells = ['MedInc', 'HouseAge', 'AveRooms', 'Population', 'MedHouseVal']
sns.pairplot(
    df[subset_cells],
    diag_kind='kde',
    corner=True
)
plt.suptitle("Pairplot for selective features", y=0.98)
plt.savefig('Pairplot.png', dpi=150)
plt.show()