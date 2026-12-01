# Resumen de RedNeuronal_PY_TF

El proyecto reúne dos ejercicios de aprendizaje automático en Python. El primero explora Fashion MNIST, entrena una red neuronal para clasificar prendas y reutiliza el modelo con fotos o con la cámara. El segundo ajusta una regresión lineal para estimar ventas a partir de la temperatura y se ejecuta de forma independiente.

## Estructura del proyecto

| Ruta | Función |
| --- | --- |
| [`operacion_01/`](operacion_01/) | Explora las imágenes de Fashion MNIST y entrena, evalúa y guarda el clasificador. |
| [`operacion_02/`](operacion_02/) | Ajusta y grafica la relación entre temperatura y ventas. |
| [`operacion_03/`](operacion_03/) | Prepara fotos o recortes de cámara y reutiliza el clasificador. Comparte el procesamiento en `preprocesamiento.py` y la carga del modelo y las etiquetas en `clasificacion.py`. |
| [`imagenes/`](imagenes/) | Carpeta para colocar fotos propias de prueba. El repositorio incluye la carpeta vacía. |
| [`modelos/`](modelos/) | Contiene el modelo entrenado `fashion_mnist.keras`. |
| [`resultados/`](resultados/) | Contiene el historial JSON de Fashion MNIST y las gráficas PNG del entrenamiento y la regresión. |
| [`requirements.txt`](requirements.txt) y [`verificar_entorno.py`](verificar_entorno.py) | Fijan las versiones de las dependencias y permiten comprobar el entorno virtual y el backend de Keras. |

## Cómo funciona

### Operación 01 · Explorar y entrenar con Fashion MNIST

[`01_explorar_dataset.py`](operacion_01/01_explorar_dataset.py) carga el dataset con `keras.datasets.fashion_mnist.load_data()`, imprime las dimensiones de los conjuntos de entrenamiento y prueba y muestra las primeras 20 imágenes con sus etiquetas. Fashion MNIST reúne 60 000 imágenes de entrenamiento y 10 000 de prueba, todas de 28 × 28 píxeles en escala de grises y etiquetadas en 10 clases de ropa, calzado y accesorios.

[`02_red_neuronal.py`](operacion_01/02_red_neuronal.py) divide los píxeles entre 255 para llevarlos al rango de 0 a 1. La red secuencial convierte cada imagen en un vector de 784 valores con `Flatten`, procesa ese vector en una capa densa de 128 neuronas con ReLU y produce 10 puntuaciones Softmax. Entrena durante 10 épocas con el optimizador Adam y la pérdida `sparse_categorical_crossentropy`. Al terminar, guarda el modelo, las métricas por época y las curvas de exactitud y pérdida.

El [historial guardado](resultados/fashion_mnist_historial.json) registra **88,39 % de exactitud** y **0,3342 de pérdida** en prueba. Esa ejecución usó el conjunto de prueba también para la validación de cada época. Con `--validacion-independiente`, el script reserva el 10 % del conjunto de entrenamiento mediante una división estratificada y usa las imágenes de prueba únicamente en la evaluación final. Ambos modos escriben el modelo y los resultados en las mismas rutas.

### Operación 02 · Estimar ventas con regresión lineal

[`01_regresion_lineal.py`](operacion_02/01_regresion_lineal.py) usa diez pares de temperatura y ventas definidos en el código. Ajusta una recta con `LinearRegression` de scikit-learn usando ocho pares y calcula R² con los dos restantes. La pendiente resultante es de unas **17,42 unidades de venta por cada °C adicional** y el **R² es 0,999666** sobre esos dos puntos. La [gráfica guardada](resultados/regresion_lineal.png) muestra los datos y la recta ajustada.

### Operación 03 · Clasificar fotos y capturas de cámara

OpenCV convierte la foto a escala de grises y estima el fondo a partir de los bordes. El preprocesamiento aísla y recorta la región principal cuando encuentra un componente suficientemente grande, conserva su proporción y la centra sobre un lienzo oscuro de 28 × 28. Normaliza los píxeles y devuelve un lote `float32` con forma `(1, 28, 28)` para el modelo.

- [`01_preprocesamiento.py`](operacion_03/01_preprocesamiento.py) muestra la foto original y la entrada de 28 × 28 que recibiría la red.
- [`02_prediccion_imagen.py`](operacion_03/02_prediccion_imagen.py) carga el modelo guardado y muestra las tres clases con las puntuaciones Softmax más altas, con las etiquetas en español e inglés.
- [`03_prediccion_camara.py`](operacion_03/03_prediccion_camara.py) abre la cámara predeterminada. Coloca una prenda en el recuadro y pulsa **Espacio** para clasificarla. La ventana muestra la primera clase y señala puntuaciones inferiores al 60 %. Pulsa **Esc** o **Q** para salir.

Las fotos reales pueden diferir mucho de las imágenes de Fashion MNIST. Una sola prenda, con margen y sobre un fondo liso de buen contraste, facilita el recorte. La puntuación Softmax refleja la preferencia del modelo entre sus diez clases y puede ser alta incluso si se equivoca.

## Cómo ejecutarlo en Windows

Corre los comandos desde la raíz del proyecto en PowerShell. Usa Python 3.12 y ejecuta la primera línea solo si todavía falta la carpeta `.venv`. La primera carga de Fashion MNIST requiere conexión si el dataset aún no está en caché.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe .\verificar_entorno.py
```

Puedes explorar el dataset, consultar la gráfica de entrenamiento ya incluida o ejecutar la regresión con estos comandos.

```powershell
.\.venv\Scripts\python.exe .\operacion_01\01_explorar_dataset.py
.\.venv\Scripts\python.exe .\operacion_01\02_red_neuronal.py --ver-graficas
.\.venv\Scripts\python.exe .\operacion_02\01_regresion_lineal.py
```

Para probar la predicción, guarda una foto en `imagenes/prenda.jpg` o reemplaza la ruta por la de tu archivo. El modelo incluido permite ejecutar la predicción directamente.

```powershell
.\.venv\Scripts\python.exe .\operacion_03\01_preprocesamiento.py ".\imagenes\prenda.jpg"
.\.venv\Scripts\python.exe .\operacion_03\02_prediccion_imagen.py ".\imagenes\prenda.jpg"
.\.venv\Scripts\python.exe .\operacion_03\03_prediccion_camara.py
```

Si necesitas generar un modelo nuevo, este comando entrena con validación independiente y reemplaza el modelo, el historial y la gráfica de Fashion MNIST. Omite `--sin-ventana` para ver las curvas al terminar.

```powershell
.\.venv\Scripts\python.exe .\operacion_01\02_red_neuronal.py --validacion-independiente --sin-ventana
```

El [README](README.md) incluye las diez etiquetas del clasificador. [COMANDOS.txt](COMANDOS.txt) reúne los comandos y las soluciones a problemas frecuentes.
