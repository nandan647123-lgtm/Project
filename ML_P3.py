import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
np.random.seed(42)
n_sample=25
x=np.sort(np.random.rand(n_sample))
y_True=np.sin(2*np.pi*x)
y=y_True+np.random.normal(scale=0.2,size=n_sample)
x_test=np.linspace(0,1,200)
def fit_and_plot(degrees,use_Ridge=False,alpha=0.001):
    plt.figure(figsize=(16,4))
    for i, degree in enumerate(degrees,1):
        poly=PolynomialFeatures(degree=degree)
        x_poly=poly.fit_transform(x.reshape(-1,1))
        x_test_poly=poly.transform(x_test.reshape(-1,1))
        model=Ridge(alpha=alpha) if use_Ridge else LinearRegression()
        model.fit(x_poly,y)
        y_prad_train=model.predict(x_poly)
        y_prad_test=model.predict(x_test_poly)
        train_mse=mean_squared_error(y,y_prad_train)
        plt.subplot(1,len(degrees),i)
        plt.scatter(x,y,color='navy',s=25,label='Training Data')
        plt.plot(x_test,np.sin(2*np.pi*x_test),color='green',label='Truesinwave')
        plt.plot(x_test,y_prad_test,color='red',label=f'degree{degree}')
        plt.title(f'Degree={degree}\n train_mse={train_mse:.3f}')
        plt.ylim(-1.5,1.5)
        plt.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig('prog3p1.png',dpi=150)
    plt.show()
print("effect of model complexity without regulariser")
fit_and_plot(degrees=[1,3,9],use_Ridge=False)

plt.figure(figsize=(16,4))
for i, alpha in enumerate([0,1e-6,1e-2,1],1):
    poly=PolynomialFeatures(degree=9)
    x_poly=poly.fit_transform(x.reshape(-1,1))
    x_test_poly=poly.transform(x_test.reshape(-1,1))
    model=Ridge(alpha=alpha) if alpha>0 else LinearRegression()
    model.fit(x_poly,y)
    y_prad_test=model.predict(x_test_poly)
    plt.subplot(1,4,i)
    plt.scatter(x,y,color='navy',s=25)
    plt.plot(x_test,np.sin(2*np.pi*x_test),color='green')
    plt.plot(x_test,y_prad_test,color='red')
    plt.title(f'lambda={alpha}')
    plt.ylim(-1.5,1.5)
plt.tight_layout()
plt.savefig('prog3.png',dpi=150)
plt.show()