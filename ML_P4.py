import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
Iris=load_iris()
x,y =Iris.data,Iris.target
feature_names=Iris.feature_names
target_names=Iris.target_names
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42,stratify=y)
model=GaussianNB()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
y_prob=model.predict_proba(x_test)
print("Accuracy:",accuracy_score(y_test,y_pred))
print("\nConfusion Matrix\n",confusion_matrix(y_test,y_pred))
print("\nClassification Report\n",classification_report(y_test,y_pred,target_names=target_names))
sample=x_test[0].reshape(1,-1)
print("\nSample:",sample)
print("class prior p(class):",model.class_prior_)
print("Posterior probabilty p(class|x)",model.predict_proba(sample))
print("Predicted Class:",target_names[model.predict(sample)[0]])
print("Actual Class;",target_names[y_test[0]])