import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

# Dataset de entrenamiento para puerta XOR
x_train = np.array([[0,0],[0,1],[1,0],[1,1]], dtype="float32")
# Usamos etiquetas binarias (0 o 1)
y_train = np.array([[0],[1],[1],[0]], dtype="float32")

# Modelo MLP simple para XOR
model = keras.Sequential([
    layers.Dense(2, input_dim=2, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# configuración del modelo
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.1),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Entrenamiento
fit_history = model.fit(x_train, y_train, epochs=500, batch_size=4, verbose=0)

# Mostrar resumen
model.summary()

# Graficar curva de pérdida y precisión
loss_curve = fit_history.history['loss']
acc_curve = fit_history.history.get('accuracy')

plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.plot(loss_curve, label='Pérdida')
plt.title('Pérdida durante el entrenamiento')
plt.xlabel('Época')
plt.legend()

if acc_curve is not None:
    plt.subplot(1,2,2)
    plt.plot(acc_curve, label='Precisión')
    plt.title('Precisión durante el entrenamiento')
    plt.xlabel('Época')
    plt.legend()

plt.tight_layout()
plt.show()

# Recuperamos bias y weights
weights_HL, biases_HL = model.layers[0].get_weights()
weights_OL, biases_OL = model.layers[1].get_weights()

print("Pesos capa oculta:\n", weights_HL)
print("Bias capa oculta:\n", biases_HL)
print("Pesos capa salida:\n", weights_OL)
print("Bias capa salida:\n", biases_OL)

# Predicciones
prediccion = model.predict(x_train)
print("Predicciones (probabilidades):\n", prediccion)
print("Predicciones (redondeadas):\n", np.round(prediccion))
print("Entradas:\n", x_train)
print("Etiquetas esperadas:\n", y_train)
