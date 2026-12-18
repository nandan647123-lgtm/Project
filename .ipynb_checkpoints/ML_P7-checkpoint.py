import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,classification_report
from sklearn.preprocessing import StandardScaler
x,y=make_moons(n_samples=500,noise=0.25,random_state=42)
scalar=StandardScaler()
x=scalar.fit_transform(x)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)
def plot_decision_boundary(model,x,y,title,ax):
    x_min,x_max=x[:,0].min()-1,x[:,0].max()+1
    y_min,y_max=x[:,1].min()-1,x[:,1].max()+1
    xx,yy=np.meshgrid(np.linspace(x_min,x_max,300),(np.linspace(y_min,y_max,300)))
    z=model.predict(np.c_[xx.ravel(),yy.ravel()])
    z=z.reshape(xx.shape)
    ax.contour(xx,yy,z,alpha=0.3,cmap='coolwarm')
    ax.scatter(x[:,0],x[:,1],c=y,cmap='coolwarm',edgecolor='k',s=30)

fig,axes=plt.subplots(1,2,figsize=(12,15))
svm_linear=SVC(kernel='linear',C=0.25)
svm_linear.fit(x_train,y_train)
y_pred_linear=svm_linear.predict(x_test)
print('linear kernal svm')
print('accuracy  : ',accuracy_score(y_pred_linear,y_test))
print(classification_report(y_test,y_pred_linear))
plot_decision_boundary(svm_linear,x,y,'linear kernal svm',axes[0])

svm_rbf=SVC(kernel='rbf',C=0.2,gamma='scale')
svm_rbf.fit(x_train,y_train)
y_pred_rbf=svm_rbf.predict(x_test)
print('Gaussion(rbf) kernal svm')
print('accuracy  : ',accuracy_score(y_test,y_pred_rbf))
print(classification_report(y_test,y_pred_rbf))
plot_decision_boundary(svm_rbf,x,y,'Gaussion(rbf) kernal svm',axes[1])
plt.savefig('prog7.png',dpi=150)