import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
columns = [ 'mpg', 'cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model_year', 'origin', 'car_name']
df_mpg = pd.read_csv( url, sep=r'\s+', names=columns, na_values='?')
df_mpg = df_mpg.dropna()
x_mpg = df_mpg[['horsepower']].astype(float).values
y_mpg = df_mpg['mpg'].values
x_train, x_test, y_train, y_test = train_test_split(x_mpg,  y_mpg, test_size=0.2, random_state=42)
print('\nPolynomial Regression on Auto MPG dataset\n')
for degree in [1, 2, 4, 5]:

    poly_model = make_pipeline( PolynomialFeatures(degree), LinearRegression() )
    poly_model.fit(x_train, y_train)
    y_pred = poly_model.predict(x_test)
    print(f'Degree {degree}: '
        f'MSE = {mean_squared_error(y_test, y_pred):.3f}, '
        f'R2 = {r2_score(y_test, y_pred):.3f}'
    )
plt.figure(figsize=(7, 6))
plt.scatter(x_mpg,  y_mpg, alpha=0.4, color='red', label='Data')
x_range = np.linspace( x_mpg.min(), x_mpg.max(), 200).reshape(-1, 1)
for degree, color in zip([1, 2, 4],['red', 'blue', 'green']):
    poly_model = make_pipeline(
        PolynomialFeatures(degree),
        LinearRegression()
    )
    poly_model.fit(x_mpg, y_mpg)
    plt.plot(
        x_range,
        poly_model.predict(x_range),
        color=color,
        label=f'Degree {degree}'
    )
plt.xlabel('Horsepower')
plt.ylabel('MPG')
plt.title('Polynomial Degree Regression: Horsepower vs MPG')
plt.legend()
plt.tight_layout()
plt.savefig('prog5.png', dpi=150)
plt.show()

print('\nLinear Regression on AutoMPG dataset\n')
plt.figure(figsize=(7, 6))
plt.scatter(x_mpg,y_mpg,alpha=0.4,color='red',)
x_range = np.linspace(x_mpg.min(),x_mpg.max(),200).reshape(-1, 1)
poly_model = make_pipeline(LinearRegression())
poly_model.fit(x_mpg, y_mpg)
plt.plot(x_range,poly_model.predict(x_range))
plt.xlabel('Horsepower')
plt.ylabel('MPG')
plt.title('Linear Degree Regression: Horsepower vs MPG')
plt.tight_layout()
plt.savefig('prog5p2.png', dpi=300)
plt.show()