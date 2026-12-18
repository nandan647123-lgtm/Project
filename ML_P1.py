import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
housing_data=fetch_california_housing(as_frame=True)
df=housing_data.frame
print("dataset loaded succesfully")
print(f"shape:{df.shape}\n")
plt.figure(figsize=(15,12))
for i,col in enumerate(df.columns):     
    plt.subplot(3,3,i+1) 
    sns.histplot((df[col]),kde=True, bins=30,color="blue",edgecolor="blue")
    plt.title(f"distribution of {col}",fontsize=11)
    plt.xlabel(col)
    plt.ylabel("frequency")

plt.suptitle("Histogram with kde or california housing features",fontsize=34,weight="bold",y=0.98)
plt.tight_layout()
plt.show()

plt.figure(figsize=(15,12))
for i,col in enumerate(df.columns):
    plt.subplot(3,3,i+1)
    sns.boxplot(x=df[col], color="red")
    plt.title(f"boxplot of {col}",fontsize=11)
    plt.xlabel(col)
    plt.ylabel("frequency")
plt.suptitle("boxplots for outerlayer detection",fontsize=14,weight="bold",y=0.98)
plt.tight_layout()
plt.savefig('boxplot.png',dpi=150)
plt.show()