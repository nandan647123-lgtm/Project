import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter
x = np.random.rand(100)
label = np.array(['class1'if xi<=0.5 else 'class2' for xi in x[:50]])
x_train = x[:50]
y_train = label
x_test = x[50:]
def knn_classify(x_train,y_train,x_query,k):
    distance = np.abs(x_train - x_query)
    nearest_idx = np.argsort(distance)[:k]
    nearest_label = y_train[nearest_idx]
    most_common=Counter(nearest_label).most_common(1)[0][0] 
    return most_common

k_values=[1,2,3,4,5,20,30]
result = {}
for k in k_values:
    prediction = [knn_classify(x_train,y_train,xi,k) for xi in x_test]
    result[k] = prediction
    print(f"\n Results for k ={k}")
    for xi,pred in zip(x_test,prediction):
        print(f"x = {xi:.4f}->{pred}")
    class1_count = prediction.count('class1')
    class2_count = prediction.count('class2')
    print(f"Summary : class1 = {class1_count} , class2 = {class2_count}")

plt.figure(figsize = (14,4))
for i,k in enumerate(k_values,1):
    plt.subplot(2,4,i)
    pred = result[k]
    color = ['blue' if p == 'class1' else 'red' for p in pred]
    plt.scatter(x_test,[0]*len(x_test),c = color,s = 40)
    color1 = ['blue' if l == 'class1' else 'red' for l in y_train]
    plt.scatter(x_train,[1]*len(x_train),c = color1,s = 60,alpha = 0.5)
    plt.axvline(x = 0.5,color = 'green',linestyle = '--',linewidth = 1)
    plt.title(f'k = {k}') 
    plt.yticks([0,1],['test','train'])

plt.tight_layout()
plt.savefig('prog6.png',dpi = 150)
plt.show()