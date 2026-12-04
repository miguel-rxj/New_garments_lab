# RedNeuronal_PY_TF

Proyecto académico con dos clasificadores de prendas y una regresión lineal. Fashion MNIST sirve para explorar y entrenar una red de 28 × 28 píxeles en escala de grises. Styles usa fotos de catálogo a color y MobileNetV2 para clasificar prendas desde una cámara, con captura manual o modo continuo. Usa Python 3.12.2, TensorFlow, Keras, NumPy, pandas, scikit-learn, Matplotlib y OpenCV.

## Guía de ejecución en Windows

### 1. Clonar e instalar

Instala Git y Python 3.12 de 64 bits con el lanzador `py` y el componente **Tcl/Tk e IDLE**, que proporciona Tkinter para la interfaz. TensorFlow se ejecuta en CPU con esta instalación y requiere Microsoft Visual C++ Redistributable de 64 bits en Windows. [Requisitos de TensorFlow para Windows](https://www.tensorflow.org/install/pip#windows-native)

Abre PowerShell en una carpeta con una ruta corta donde tengas permiso de escritura, por ejemplo `C:\dev`. TensorFlow contiene archivos con nombres largos que pueden superar el límite de rutas de Windows. Si ya descargaste o clonaste el repositorio, abre PowerShell en su raíz y empieza en `py -3.12 --version`. [Rutas largas en Windows](https://docs.python.org/3.12/using/windows.html#removing-the-max-path-limitation)

```powershell
git clone https://github.com/miguel-rxj/New_garments_lab.git garments-lab
cd garments-lab
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe .\verificar_entorno.py
```

Ejecuta los comandos siguientes desde la raíz del repositorio. La ruta directa al intérprete funciona sin activar el entorno. El verificador debe mostrar que las importaciones funcionan y que Keras usa TensorFlow. En un clon recién instalado, las rutas de Styles aparecen como pendientes hasta que prepares sus datos y entrenes el modelo.

### 2. Comprobar la instalación y abrir la interfaz

```powershell
.\.venv\Scripts\python.exe .\operacion_02\01_regresion_lineal.py --sin-ventana
.\.venv\Scripts\python.exe .\iniciar_interfaz.py
```

La regresión debe imprimir sus métricas y guardar `resultados/regresion_lineal.png`. Puedes abrir la interfaz desde el primer inicio y usar las vistas **Entrenamiento** y **Resultados**. Para clasificar prendas, genera primero el modelo de la opción que quieras usar.

### 3. Preparar la clasificación

**Fashion MNIST.** Entrena el modelo con el comando siguiente. Keras descarga el conjunto de datos la primera vez. Cuando termine, guarda una foto de una sola prenda como `imagenes/prenda.jpg` o sustituye la ruta del segundo comando por la de tu foto.

```powershell
.\.venv\Scripts\python.exe .\operacion_01\02_red_neuronal.py --sin-ventana
.\.venv\Scripts\python.exe .\operacion_03\02_prediccion_imagen.py ".\imagenes\prenda.jpg" --sin-ventana
```

**Styles.** Si quieres usar este clasificador, descarga el ZIP de la versión pequeña del catálogo, que contiene `styles.csv` y `images/` con fotos JPG. Guárdalo en la raíz con el nombre `archive.zip` o pasa la ruta real con `--zip`. [Fashion Product Images (Small) en Kaggle](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)

```powershell
.\.venv\Scripts\python.exe .\operacion_04\00_preparar_datos.py --zip ".\archive.zip"
.\.venv\Scripts\python.exe -X utf8 .\operacion_04\01_entrenar_styles.py --rapido --sin-ventana
```

El primer comando extrae y valida el catálogo. El segundo descarga los pesos de ImageNet si faltan y genera `modelos/styles_articletype.keras` junto con `styles_clases.json` y `styles_config.json` en la misma carpeta. `-X utf8` permite redirigir la salida a un archivo sin errores de codificación. El modo rápido comprueba el flujo con un subconjunto. Consulta la operación 04 para entrenar con la selección completa.

**Cámara.** Selecciona el modelo entrenado en la vista **Cámara**. Para usarla necesitas una webcam disponible y permisos de cámara para aplicaciones de escritorio en Windows. La vista en directo se muestra como un espejo en Tkinter y OpenCV. El modelo recibe el recorte de la imagen original.

### Problemas frecuentes

| Síntoma | Qué revisar |
| --- | --- |
| PowerShell no reconoce `py` | Instala el lanzador de Python o usa `python -m venv .venv` después de comprobar con `python --version` que apunta a Python 3.12. |
| Pip no encuentra una versión de `requirements.txt` | Confirma que usas Python 3.12 de 64 bits. Si tu índice de paquetes no tiene las versiones fijadas y tu red permite PyPI, prueba `.\.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple -r .\requirements.txt`. |
| Pip indica un error de ruta al instalar TensorFlow | Clona en una ruta más corta y crea allí un entorno nuevo con `py -3.12 -m venv .venv`. |
| Falla la importación de `tkinter` | Comprueba Tcl/Tk con `.\.venv\Scripts\python.exe -m tkinter`. Si falta, modifica la instalación de Python y agrega **Tcl/Tk e IDLE**. |
| Keras informa de otro backend | Ejecuta `$env:KERAS_BACKEND = "tensorflow"` en la misma sesión de PowerShell antes de abrir el proyecto. |
| Falta un modelo o un reporte | Ejecuta el entrenamiento o la operación que lo genera. Los archivos aparecen en `modelos/` y `resultados/`. |
| Falla una descarga en la primera ejecución | Comprueba la conexión. Fashion MNIST requiere acceso a su conjunto de datos, y Styles necesita el ZIP y los pesos de ImageNet. |
| La cámara no abre | Concede acceso a las aplicaciones de escritorio en Configuración de Windows y cierra otras aplicaciones que usen la webcam. |

### Archivos locales

Git conserva el código, la documentación, `requirements.txt`, la tipografía con su licencia y los archivos `.gitkeep`. El entorno `.venv/`, la caché de Keras, los datos de entrenamiento, los modelos, las imágenes de prueba y los resultados se preparan en cada equipo. El `.gitignore` también cubre la configuración local del editor, las credenciales y los archivos temporales.

## Interfaz de escritorio

Desde PowerShell, en la raíz del proyecto y con las dependencias instaladas, abre el laboratorio.

```powershell
.\.venv\Scripts\python.exe .\iniciar_interfaz.py
```

- **Cámara** permite elegir Styles o Fashion MNIST, capturar con **Espacio** y alternar el modo continuo con **C**. Muestra los FPS, el recuadro, la entrada al modelo y las tres mejores categorías. **Esc** o **Q** cierran la aplicación desde esta vista.
- **Imagen** abre una foto local para observar el preprocesamiento o clasificarla con el modelo elegido.
- **Entrenamiento** prepara el catálogo Styles, configura ambos entrenamientos, explora Fashion MNIST, ejecuta la regresión y verifica el entorno.
- **Resultados** muestra las gráficas, las métricas y los reportes en la misma ventana.

La interfaz usa modo oscuro con texto blanco en todas las vistas y diálogos. Usa Tkinter, Pillow y la tipografía Geist incluida en `interfaz/fuentes/` con su licencia. En Windows la registra para el proceso. Si Tk no tiene acceso a Geist, usa una tipografía del sistema.

## Estructura

```text
RedNeuronal_PY_TF/
├── operacion_01/
│   ├── 01_explorar_dataset.py
│   └── 02_red_neuronal.py
├── operacion_02/
│   └── 01_regresion_lineal.py
├── operacion_03/
│   ├── 01_preprocesamiento.py
│   ├── 02_prediccion_imagen.py
│   ├── 03_prediccion_camara.py
│   ├── clasificacion.py
│   └── preprocesamiento.py
├── operacion_04/
│   ├── 00_preparar_datos.py
│   ├── 01_entrenar_styles.py
│   ├── datos_styles.py
│   ├── etiquetas_styles.py
│   ├── preprocesamiento_rgb.py
│   └── clasificacion_styles.py
├── datos/                     # Se genera al preparar Styles
├── interfaz/
├── iniciar_interfaz.py
├── imagenes/
├── modelos/
├── resultados/
├── verificar_entorno.py
├── requirements.txt
├── COMANDOS.txt
├── README.md
└── .gitignore
```

Si usas VS Code, selecciona `.venv\Scripts\python.exe` con **Python: Select Interpreter**. Los bloques de las operaciones 01 a 03 usan `python`. Para ejecutarlos tal como aparecen, activa antes el entorno con `.\.venv\Scripts\Activate.ps1`. También puedes sustituir `python` por `.\.venv\Scripts\python.exe`. [Referencia de comandos de PowerShell](COMANDOS.txt)

## Operación 01 · Fashion MNIST

```powershell
python .\operacion_01\01_explorar_dataset.py
python .\operacion_01\02_red_neuronal.py
python .\operacion_01\02_red_neuronal.py --ver-graficas
```

Keras descarga Fashion MNIST automáticamente la primera vez. El explorador informa del tamaño de los conjuntos y muestra las primeras 20 imágenes de entrenamiento. La red recibe imágenes de 28 × 28 en escala de grises, con píxeles normalizados de 0 a 1. `Flatten` convierte cada imagen en 784 valores, una capa densa de 128 neuronas aplica ReLU y la capa densa final aplica Softmax a las 10 categorías. El entrenamiento dura 10 épocas con Adam, pérdida `sparse_categorical_crossentropy` y métrica `accuracy`.

El ejercicio original usa el conjunto de prueba para observar la validación tras cada época y para evaluar al final. Si se consultan las curvas para decidir cambios del modelo, esa evaluación puede resultar optimista. Con `--validacion-independiente` el programa reserva el 10 % del entrenamiento de forma estratificada para validación y utiliza el conjunto de prueba solo en la evaluación final. Ambos modos escriben en las mismas rutas.

La exactitud (`accuracy`) es la proporción de etiquetas acertadas. La pérdida mide la discrepancia entre las puntuaciones del modelo y las etiquetas, y penaliza especialmente los errores con puntuaciones altas. Una brecha creciente entre las curvas de entrenamiento y validación puede indicar sobreajuste.

| Archivo generado | Contenido |
| --- | --- |
| `modelos/fashion_mnist.keras` | Modelo entrenado |
| `resultados/fashion_mnist_historial.json` | Métricas por época, modo de validación y evaluación final |
| `resultados/fashion_mnist_entrenamiento.png` | Curvas de exactitud y pérdida a 220 dpi |

El entrenamiento muestra las gráficas mediante Matplotlib. Puedes volver a abrir el PNG con `--ver-graficas`. Añade `--sin-ventana` al comando de entrenamiento si solo necesitas los archivos.

## Operación 02 · Regresión lineal

```powershell
python .\operacion_02\01_regresion_lineal.py
```

Usa los diez pares originales de temperatura y ventas, ajusta `LinearRegression` con el 80 % de los datos y calcula R² sobre el 20 % restante. Muestra la dispersión y la recta y guarda la gráfica en `resultados/regresion_lineal.png`. La pendiente estima el cambio de ventas por cada grado adicional. El intercepto representa el valor de la recta a 0 °C, fuera del rango observado. R² compara el error del modelo con el de predecir la media del conjunto evaluado. Puede ser negativo y, en este ejercicio, se calcula con solo dos observaciones de prueba.

## Operación 03 · Predicción

Guarda una foto de una sola prenda en `imagenes/prenda.jpg` o indica su ruta como argumento. Deja un margen de fondo liso alrededor de la prenda y procura que haya contraste.

```powershell
python .\operacion_03\01_preprocesamiento.py ".\imagenes\prenda.jpg"
python .\operacion_03\02_prediccion_imagen.py ".\imagenes\prenda.jpg"
python .\operacion_03\03_prediccion_camara.py --modelo fashion_mnist
```

El primer comando muestra la foto y su versión preprocesada. El módulo convierte la imagen a gris, estima el fondo usando los bordes y, si encuentra una región suficientemente grande, aísla y recorta el componente principal. Conserva la proporción y centra la prenda clara sobre un fondo oscuro de 28 × 28. Luego normaliza y agrega la dimensión de lote para obtener `(1, 28, 28)`. El segundo comando carga el modelo entrenado y muestra las tres categorías con mayor puntuación, con sus nombres en inglés y español.

| Etiqueta | Fashion MNIST | Español |
| --- | --- | --- |
| 0 | T-shirt/top | Camiseta o top |
| 1 | Trouser | Pantalón |
| 2 | Pullover | Suéter |
| 3 | Dress | Vestido |
| 4 | Coat | Abrigo |
| 5 | Sandal | Sandalia |
| 6 | Shirt | Camisa |
| 7 | Sneaker | Zapatilla deportiva |
| 8 | Bag | Bolso |
| 9 | Ankle boot | Botín |

Para la cámara, coloca la prenda dentro del recuadro y pulsa **Espacio** para clasificar esa región. Aparecerán la categoría, su puntuación y una vista ampliada de la entrada de 28 × 28. El aviso de puntuación baja aparece por debajo de 60 %. Pulsa **Esc** o **Q** para salir y liberar la cámara. La vista en directo se muestra en memoria. La clasificación solo se ejecuta cuando pulsas Espacio y las capturas no se guardan.

Fashion MNIST contiene imágenes pequeñas en escala de grises con fondos simples. Sombras, fondos con textura, varias prendas y encuadres cerrados pueden dificultar el recorte y la clasificación. La demostración con la cámara es experimental y puede requerir entrenamiento con un conjunto de datos más representativo. Una puntuación Softmax expresa la preferencia del modelo entre sus diez categorías y puede ser alta incluso en una predicción equivocada.

## Operación 04 · Clasificar ropa con Styles

### Preparar el catálogo

Coloca `archive.zip` en la raíz o en `datos/`. El script también busca en `Downloads` y admite `--zip "C:\ruta\archive.zip"`. Conserva el ZIP original, detecta la copia `myntradataset/` y omite la duplicación si coincide con el catálogo principal. Revisa los IDs y los JPG, guarda el manifiesto `datos/styles_validas.csv` y mide una muestra de 300 imágenes en `resultados/styles_resolucion.txt`. Usa `--forzar` para sustituir la extracción local.

```powershell
.\.venv\Scripts\python.exe .\operacion_04\00_preparar_datos.py
.\.venv\Scripts\python.exe .\verificar_entorno.py
```

### Entrenar y evaluar

El entrenamiento utiliza `articleType` en las categorías `Apparel` y `Footwear`. Por defecto, selecciona clases con 400 imágenes o más y muestrea hasta 1 500 por clase. Usa semilla 42 y divide los datos de forma estratificada en entrenamiento, validación y prueba (80/10/10). El conjunto de prueba se utiliza en la evaluación final.

La entrada conserva las proporciones de la foto RGB y usa un borde blanco. El tamaño automático es 128 si la mediana del lado mayor es de hasta 100 píxeles y 224 si supera ese valor. Puedes elegir 96, 128, 160, 192 o 224 con `--tam-imagen`. MobileNetV2 parte de pesos ImageNet y el modelo guardado incorpora la normalización de esos pesos. La fase 1 entrena la capa de clasificación y la fase 2 ajusta las últimas capas de la base.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\operacion_04\01_entrenar_styles.py --rapido --sin-ventana
.\.venv\Scripts\python.exe -X utf8 .\operacion_04\01_entrenar_styles.py --sin-ventana
```

El modo rápido usa hasta 32 imágenes por clase y una época por fase. Ambos comandos escriben en las mismas rutas. El entrenamiento completo muestra una estimación a partir del modo rápido si su historial está disponible. El primer uso descarga los pesos de ImageNet en la caché local `.keras/`. Para trabajar sin red, consigue el archivo oficial `no_top.h5` correspondiente al tamaño elegido y pásalo con `--pesos-imagenet RUTA`. Para ejecutar solo la primera fase, usa `--epocas-fase2 0`.

| Salida | Contenido |
| --- | --- |
| `modelos/styles_articletype.keras` | Modelo elegido por pérdida de validación. |
| `modelos/styles_clases.json`, `modelos/styles_config.json` | Clases ordenadas en inglés y español, tamaño y configuración de entrada. |
| `resultados/styles_distribucion_clases.csv` | Conteos por clase antes y después de la selección. |
| `resultados/styles_historial.json`, `resultados/styles_curvas.png` | Métricas por época, tiempos y curvas de entrenamiento. |
| `resultados/styles_matriz_confusion.png`, `resultados/styles_reporte.txt` | Matriz de confusión, métricas por clase y exactitudes top-1 y top-3 de prueba. |

### Cámara y reutilización

```powershell
.\.venv\Scripts\python.exe .\operacion_03\03_prediccion_camara.py --modelo styles --cada 5
```

**Espacio** clasifica una captura, **C** alterna entre manual y continuo, y **Esc** o **Q** cierra la ventana. En continuo se intenta clasificar cada cinco fotogramas y se omiten turnos mientras se procesa una inferencia. La ventana muestra las tres mejores clases, sus puntuaciones y los FPS. Si omites `--modelo`, se usa Styles cuando su modelo está presente y Fashion MNIST en caso contrario.

Styles aprende con fotos de catálogo, principalmente de fondo limpio y con la prenda centrada. La muestra del ZIP analizado tiene una resolución mediana de 60 × 80 píxeles. El rendimiento puede caer con la cámara. Usa buena iluminación, un fondo liso en contraste con la prenda y deja margen dentro del recuadro.

La interfaz de Tkinter reutiliza la captura de OpenCV, el preprocesamiento RGB y los clasificadores. La lectura de cámara y la inferencia se ejecutan en segundo plano. Tkinter consulta los fotogramas y las predicciones con `after()` y actualiza el lienzo desde el hilo de la interfaz.
