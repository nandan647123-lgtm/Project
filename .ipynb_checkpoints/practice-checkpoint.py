import numpy as np
import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt 
from sklearn.datasets import fetch_california_housing
housing_data = fetch_california_housing(as_frame = True)
df = housing_data.frame
print("dataset loaded succesfully")
print(f"shape:{df.shape}")
plt.figure(figsize=(15,12))
for i,col in enumerate (df.columns):
    plt.subplot(3,3,i+1)
    sns.histplot(kde=True,bins =30, edgecolor="blue",color="blue")
    plt.title(f"distribution of {col} in histplot",fontsize = 12)
    plt.xlabel(col)
    plt.ylabel("frequency")

plt.suptitle("histgram with clifornia housing dataset",fontsize= 34, weight = "bold" ,y=0.98)
plt.tight_layout()
plt.show()
plt.figure(figsize=(15,12))
for i,col in enumerate (df.columns):
    plt.subplot(3,3,i+1)
    sns.boxplot(y=df[col],color="blue")
    plt.title(f"distribution of {col} ",fontsize = 12)
    plt.xlabel(col)
    plt.ylabel("frequency")

plt.suptitle("boxplot with clifornia housing dataset",fontsize= 34, weight = "bold" ,y=0.98)
plt.tight_layout()
plt.show()