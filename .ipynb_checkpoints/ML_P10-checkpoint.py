import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
 
np.random.seed(42)

X, y = make_moons(n_samples=400, noise=0.25, random_state=42)
y = y.reshape(-1, 1)
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42)
 

def sigmoid(z):
    return 1 / (1 + np.exp(-z))
 
def sigmoid_derivative(a):
    return a * (1 - a)
 
def relu(z):
    return np.maximum(0, z)
 
def relu_derivative(z):
    return (z > 0).astype(float)
    
class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, lr=0.1, lam=0.0):
        self.lr = lr
        self.lam = lam
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2 / hidden_size)
        self.b2 = np.zeros((1, output_size))
 
    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2
 
    def compute_loss(self, y, y_hat):
        m = y.shape[0]
        eps = 1e-8
        data_loss = -np.mean(y * np.log(y_hat + eps) + (1 - y) * np.log(1 - y_hat + eps))
        reg_loss = (self.lam / (2 * m)) * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
        return data_loss + reg_loss
 
    def backward(self, X, y, y_hat):
        m = X.shape[0]
        dz2 = y_hat - y
        dW2 = (self.a1.T @ dz2) / m + (self.lam / m) * self.W2
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
 
        da1 = dz2 @ self.W2.T
        dz1 = da1 * relu_derivative(self.z1)
        dW1 = (X.T @ dz1) / m + (self.lam / m) * self.W1
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
 
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
 
    def train(self, X, y, X_val, y_val, epochs=2000):
        train_losses, val_losses = [], []
        for epoch in range(epochs):
            y_hat = self.forward(X)
            loss = self.compute_loss(y, y_hat)
            self.backward(X, y, y_hat)
 
            val_hat = self.forward(X_val)
            val_loss = self.compute_loss(y_val, val_hat)
 
            train_losses.append(loss)
            val_losses.append(val_loss)
            if epoch % 400 == 0:
                print(f"Epoch {epoch}: Train Loss={loss:.4f}, Val Loss={val_loss:.4f}")
        return train_losses, val_losses
 
    def predict(self, X):
        return (self.forward(X) > 0.5).astype(int)

print("Training WITHOUT regularization (lambda = 0)")
nn_plain = NeuralNetwork(input_size=2, hidden_size=20, output_size=1, lr=0.5, lam=0.0)
tr_loss1, val_loss1 = nn_plain.train(X_train, y_train, X_test, y_test, epochs=2000)
train_acc1 = np.mean(nn_plain.predict(X_train) == y_train)
test_acc1 = np.mean(nn_plain.predict(X_test) == y_test)
print(f"Train Accuracy={train_acc1:.4f}, Test Accuracy={test_acc1:.4f}")
 

print("\nTraining WITH regularization (lambda = 0.5)")
nn_reg = NeuralNetwork(input_size=2, hidden_size=20, output_size=1, lr=0.5, lam=0.5)
tr_loss2, val_loss2 = nn_reg.train(X_train, y_train, X_test, y_test, epochs=2000)
train_acc2 = np.mean(nn_reg.predict(X_train) == y_train)
test_acc2 = np.mean(nn_reg.predict(X_test) == y_test)
print(f"Train Accuracy={train_acc2:.4f}, Test Accuracy={test_acc2:.4f}")
 

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(tr_loss1, label='Train Loss (lambda=0)')
plt.plot(val_loss1, label='Val Loss (lambda=0)')
plt.title('Without Regularization')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
 
plt.subplot(1, 2, 2)
plt.plot(tr_loss2, label='Train Loss (lambda=0.5)')
plt.plot(val_loss2, label='Val Loss (lambda=0.5)')
plt.title('With Regularization (Weight Decay)')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
plt.tight_layout()
plt.savefig('nn_loss_curves.png', dpi=150)
plt.show()