import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
 
data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names
target_names = data.target_names
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
 
dt_model = DecisionTreeClassifier(criterion='gini', max_depth=4, random_state=42)
dt_model.fit(X_train, y_train)
 
y_pred = dt_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred, target_names=target_names))
 
importances = dt_model.feature_importances_
top_idx = np.argsort(importances)[::-1][:10]
print("\nTop 10 Important Features:")
for idx in top_idx:
    print(f"{feature_names[idx]}: {importances[idx]:.4f}")
plt.figure(figsize=(20, 10))
plot_tree(dt_model, feature_names=feature_names, class_names=target_names,
          filled=True, rounded=True, fontsize=8)
plt.title('Decision Tree - Breast Cancer Classification')
plt.savefig('decision_tree.png', dpi=150)
plt.show()
 
new_sample = X_test[0].reshape(1, -1)
prediction = dt_model.predict(new_sample)
prediction_prob = dt_model.predict_proba(new_sample)
print("\nNew Sample Features (first 5):", new_sample[0][:5])
print("Predicted Class:", target_names[prediction[0]])
print("Prediction Probabilities:", prediction_prob)
print("Actual Class:", target_names[y_test[0]])