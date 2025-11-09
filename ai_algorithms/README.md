# AI Algorithms - Practica #4

Contiene cuatro scripts que muestran ejemplos básicos de ML/NN:

- `xor_keras.py`: red MLP con Keras/TensorFlow que resuelve la puerta XOR. Grafica la pérdida y muestra pesos/predicciones.
- `xor_backprop_numpy.py`: implementación manual (numpy) de backprop para XOR (red 2-2-1).
- `iris_knn.py`: clasificación supervisada con KNN usando el dataset Iris.
- `kmeans_clustering.py`: clustering con KMeans en datos sintéticos.

Requisitos

Instala dependencias (se recomienda usar un entorno virtual):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nota: `tensorflow` puede ser pesado en Windows; si prefieres evitar TensorFlow, puedes ejecutar `xor_backprop_numpy.py` y los scripts de scikit-learn.

Ejecutar cada script (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1

python .\xor_keras.py
python .\xor_backprop_numpy.py
python .\iris_knn.py
python .\kmeans_clustering.py
```

Cada script imprimirá resultados en consola; los que generan gráficas abrirán ventanas (matplotlib).
