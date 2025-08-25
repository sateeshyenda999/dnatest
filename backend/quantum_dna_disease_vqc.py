import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import pennylane as qml

class DataContainer:
    def __init__(self, X_train, X_val, X_test, y_train, y_val, y_test):
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test

def load_or_make_data(csv_path=None, n_features=8):
    if csv_path:
        df = pd.read_csv(csv_path)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
    else:
        X = np.random.rand(200, n_features)
        y = np.random.randint(0, 2, 200)
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42)
    return DataContainer(X_train, X_val, X_test, y_train, y_val, y_test)

def train_baseline(data):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(data.X_train, data.y_train)
    y_pred = clf.predict(data.X_test)
    return {
        "test": {
            "accuracy": accuracy_score(data.y_test, y_pred),
            "f1": f1_score(data.y_test, y_pred),
        }
    }

# --- Quantum VQC ---
dev = qml.device("default.qubit", wires=8)

def layer(weights):
    for i in range(len(weights)):
        qml.RY(weights[i], wires=i)
    for i in range(len(weights)-1):
        qml.CNOT(wires=[i, i+1])

@qml.qnode(dev)
def circuit(inputs, weights):
    for i in range(len(inputs)):
        qml.RY(np.pi * inputs[i], wires=i)
    for w in weights:
        layer(w)
    return [qml.expval(qml.PauliZ(i)) for i in range(len(inputs))]

class VQC:
    def __init__(self, n_features=8, layers=2):
        self.n_features = n_features
        self.layers = layers
        self.weights = np.random.rand(layers, n_features)
    def fit(self, X_train, y_train, X_val, y_val, epochs=10, lr=0.1, batch=16):
        opt = qml.GradientDescentOptimizer(lr)
        for _ in range(epochs):
            for i in range(0, len(X_train), batch):
                X_batch = X_train[i:i+batch]
                y_batch = y_train[i:i+batch]
                def cost(w):
                    loss = 0
                    for xi, yi in zip(X_batch, y_batch):
                        pred = np.mean(circuit(xi, w))
                        loss += (pred - yi) ** 2
                    return loss / len(X_batch)
                self.weights = opt.step(cost, self.weights)
    def predict_proba(self, X):
        preds = []
        for xi in X:
            p = (np.mean(circuit(xi, self.weights)) + 1)/2
            preds.append([1-p, p])
        return np.array(preds)

def evaluate_split(y_true, y_proba):
    y_pred = y_proba[:,1] > 0.5
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_proba[:,1])
    }
