# examples/neural_network.py
import numpy as np
from ..core.tensor import Tensor
from ..models.nn import MLP, Linear, Sequential, ReLU
from ..algorithms.optimizers import Adam
from ..utils.data_loader import DataLoader, Dataset

def linear_regression():
    print("Linear Regression Example")
    
    np.random.seed(42)
    n_samples = 1000
    n_features = 5
    
    X = np.random.randn(n_samples, n_features)
    true_weights = np.random.randn(n_features, 1)
    true_bias = 2.0
    y = X @ true_weights + true_bias + 0.1 * np.random.randn(n_samples, 1)
    
    model = Linear(n_features, 1)
    optimizer = Adam(model.parameters(), lr=0.01)
    
    dataset = Dataset(X, y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    for epoch in range(100):
        total_loss = 0
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            
            predictions = model(batch_X)
            loss = ((predictions - batch_y) ** 2).mean()
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.data
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss/len(dataloader):.4f}")
    
    print(f"True weights: {true_weights.flatten()}")
    print(f"Learned weights: {model.weight.data.flatten()}")
    print(f"True bias: {true_bias}")
    print(f"Learned bias: {model.bias.data[0]:.4f}")

def mnist_classification():
    print("\nMNIST-style Classification Example")
    
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    X, y = make_classification(n_samples=2000, n_features=20, n_classes=3, n_informative=15, random_state=42)
    y_onehot = np.eye(3)[y]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)
    
    model = MLP([20, 64, 32, 3], activation='relu')
    optimizer = Adam(model.parameters(), lr=0.001)
    
    train_dataset = Dataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    test_dataset = Dataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    def accuracy(predictions, labels):
        pred_classes = np.argmax(predictions.data, axis=1)
        true_classes = np.argmax(labels.data, axis=1)
        return np.mean(pred_classes == true_classes)
    
    for epoch in range(50):
        model.network.layers[-1].requires_grad = True
        
        train_acc = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            
            logits = model(batch_X)
            loss = (-batch_y * logits.log_softmax()).mean()
            
            loss.backward()
            optimizer.step()
            
            train_acc += accuracy(logits, batch_y)
        
        if epoch % 10 == 0:
            test_acc = 0
            for batch_X, batch_y in test_loader:
                logits = model(batch_X)
                test_acc += accuracy(logits, batch_y)
            
            print(f"Epoch {epoch}, Train Acc: {train_acc/len(train_loader):.4f}, "
                  f"Test Acc: {test_acc/len(test_loader):.4f}")

if __name__ == "__main__":
    linear_regression()
    mnist_classification()