import numpy as np

# Implementación simple de una red 2-2-1 con backprop en numpy para XOR
# Funciones de activación

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)

# Datos XOR
X = np.array([[0,0],[0,1],[1,0],[1,1]])
Y = np.array([[0],[1],[1],[0]])

# Inicialización
rng = np.random.default_rng(42)
W1 = rng.normal(scale=1.0, size=(2,2))  # pesos input->hidden (2x2)
b1 = np.zeros((1,2))
W2 = rng.normal(scale=1.0, size=(2,1))  # pesos hidden->out (2x1)
b2 = np.zeros((1,1))

lr = 0.5
epochs = 10000

for epoch in range(epochs):
    # Forward
    Z1 = X.dot(W1) + b1  # (4x2)
    A1 = sigmoid(Z1)
    Z2 = A1.dot(W2) + b2  # (4x1)
    A2 = sigmoid(Z2)

    # Loss (MSE)
    loss = np.mean((Y - A2) ** 2)

    # Backprop
    dA2 = -(Y - A2)  # derivative of MSE wrt A2
    dZ2 = dA2 * sigmoid_deriv(Z2)
    dW2 = A1.T.dot(dZ2) / X.shape[0]
    db2 = np.mean(dZ2, axis=0, keepdims=True)

    dA1 = dZ2.dot(W2.T)
    dZ1 = dA1 * sigmoid_deriv(Z1)
    dW1 = X.T.dot(dZ1) / X.shape[0]
    db1 = np.mean(dZ1, axis=0, keepdims=True)

    # Actualizar
    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1

    if epoch % 2000 == 0:
        print(f"Epoch {epoch}, loss={loss:.6f}")

# Resultados finales
Z1 = X.dot(W1) + b1
A1 = sigmoid(Z1)
Z2 = A1.dot(W2) + b2
A2 = sigmoid(Z2)

print('\nPredicciones (probabilidades):')
print(A2)
print('\nPredicciones (redondeadas):')
print(np.round(A2))
print('\nEtiquetas esperadas:')
print(Y)
