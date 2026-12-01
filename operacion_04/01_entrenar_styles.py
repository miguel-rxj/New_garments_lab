import argparse
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from operacion_04.datos_styles import (
    COLOR_RELLENO, DATOS, EXTRACCION_PENDIENTE, MODELOS, RAIZ, RESULTADOS, RUTA_CLASES, RUTA_CONFIG,
    RUTA_MODELO, SEMILLA, TAMANOS, VERSION_PREPROCESAMIENTO,
)
from operacion_04.etiquetas_styles import TRADUCCIONES

os.environ.setdefault("KERAS_HOME", str(RAIZ / ".keras"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


LOTE = 32
TOPE_RAPIDO = 32
RUTA_HISTORIAL = RESULTADOS / "styles_historial.json"


def seleccionar_datos(minimo, maximo, rapido):
    if EXTRACCION_PENDIENTE.exists() or not (DATOS / "styles_validas.csv").is_file():
        raise FileNotFoundError("Ejecuta primero operacion_04/00_preparar_datos.py.")
    tabla = pd.read_csv(DATOS / "styles_validas.csv", dtype={"id": "string"})
    completas = tabla.dropna(subset=["masterCategory", "articleType"])
    prendas = completas.loc[completas["masterCategory"].isin(["Apparel", "Footwear"])]
    contradictorias = prendas.groupby("id")["articleType"].nunique().gt(1)
    if contradictorias.any():
        raise ValueError(f"Hay {int(contradictorias.sum())} imágenes con etiquetas contradictorias.")
    prendas = prendas.drop_duplicates(subset="id")
    grupos = prendas.groupby("articleType", sort=True)
    disponibles = grupos.size()
    elegidas = disponibles.loc[disponibles >= minimo].index.tolist()
    if len(elegidas) < 2:
        raise ValueError("Se necesitan al menos dos clases. Revisa --min-muestras.")
    tope = min(maximo, TOPE_RAPIDO) if rapido else maximo
    datos = pd.concat([grupos.get_group(clase).sample(min(tope, disponibles[clase]), random_state=SEMILLA)
                       for clase in elegidas], ignore_index=True)
    conteos = (pd.DataFrame({
        "disponibles_total": completas["articleType"].value_counts(),
        "disponibles_apparel_footwear": disponibles,
        "seleccionadas": datos["articleType"].value_counts(),
    }).fillna(0).astype(int).sort_index())
    conteos.index.name = "articleType"
    RESULTADOS.mkdir(exist_ok=True)
    conteos.to_csv(RESULTADOS / "styles_distribucion_clases.csv")
    usadas = conteos.loc[elegidas, "seleccionadas"]
    print(f"Filas sin etiqueta o categoría: {len(tabla) - len(completas):,}")
    print(conteos.loc[conteos["disponibles_apparel_footwear"] > 0].to_string())
    print(f"Selección: {len(elegidas)} clases y {len(datos):,} imágenes.", flush=True)
    if usadas.min() == usadas.max():
        print(f"Todas las clases aportan {usadas.max():,} imágenes.")
    else:
        mayores = ", ".join(usadas.index[usadas == usadas.max()])
        menores = ", ".join(usadas.index[usadas == usadas.min()])
        print(f"Mayor cantidad: {mayores} ({usadas.max():,}). Menor: {menores} ({usadas.min():,}).")
    clases = [{"en": nombre, "es": TRADUCCIONES.get(nombre, nombre)} for nombre in elegidas]
    datos["etiqueta"] = datos["articleType"].map({clase["en"]: i for i, clase in enumerate(clases)})
    return datos, clases


def resolver_tamano(tamano):
    if tamano is not None:
        print(f"Entrada de {tamano} × {tamano} indicada mediante --tam-imagen.")
        return tamano
    ruta = RESULTADOS / "styles_resolucion.txt"
    if not ruta.is_file():
        raise FileNotFoundError("Falta styles_resolucion.txt. Ejecuta 00_preparar_datos.py.")
    lado = json.loads(ruta.read_text(encoding="utf-8"))["mediana_lado_mayor"]
    tamano = 128 if lado <= 100 else 224
    comparacion = "hasta 100 px" if lado <= 100 else "más de 100 px"
    print(f"Entrada elegida: {tamano} × {tamano}. La mediana del lado mayor es {lado:g} px ({comparacion}).")
    return tamano


def dividir(datos):
    entrenamiento, resto = train_test_split(
        datos, test_size=0.20, random_state=SEMILLA, stratify=datos["etiqueta"],
    )
    validacion, prueba = train_test_split(
        resto, test_size=0.50, random_state=SEMILLA, stratify=resto["etiqueta"],
    )
    print(f"División: {len(entrenamiento):,} entrenamiento, "
          f"{len(validacion):,} validación y {len(prueba):,} prueba.")
    return entrenamiento, validacion, prueba


def construir_dataset(datos, tam, cache, entrenar=False):
    rutas = [str(DATOS / "images" / f"{identificador}.jpg") for identificador in datos["id"]]
    dataset = tf.data.Dataset.from_tensor_slices((rutas, datos["etiqueta"].to_numpy(dtype=np.int32)))

    def cargar(ruta, etiqueta):
        imagen = tf.io.decode_jpeg(tf.io.read_file(ruta), channels=3)
        forma = tf.shape(imagen)[:2]
        escala = tam / tf.cast(tf.reduce_max(forma), tf.float64)
        medidas = tf.maximum(1, tf.cast(tf.round(tf.cast(forma, tf.float64) * escala), tf.int32))
        imagen = tf.cond(
            escala < 1,
            lambda: tf.image.resize(imagen, medidas, method="area"),
            lambda: tf.image.resize(imagen, medidas, method="bilinear"),
        )
        imagen = tf.cast(tf.clip_by_value(tf.round(imagen), 0, 255), tf.uint8)
        comienzo = (tam - medidas) // 2
        final = tam - medidas - comienzo
        imagen = tf.pad(imagen, [[comienzo[0], final[0]], [comienzo[1], final[1]], [0, 0]],
                        constant_values=COLOR_RELLENO[0])
        return tf.ensure_shape(imagen, (tam, tam, 3)), etiqueta

    opciones = tf.data.Options()
    opciones.threading.private_threadpool_size = 4
    dataset = dataset.with_options(opciones).map(cargar, num_parallel_calls=tf.data.AUTOTUNE)
    if cache is not None:
        dataset = dataset.cache(str(cache))
    if entrenar:
        dataset = dataset.shuffle(min(1024, len(datos)), seed=SEMILLA)
    return dataset.batch(LOTE).prefetch(tf.data.AUTOTUNE)


def construir_modelo(tam, numero_clases, pesos):
    keras = tf.keras
    try:
        base = keras.applications.MobileNetV2(
            include_top=False, weights=str(pesos) if pesos else "imagenet", input_shape=(tam, tam, 3),
        )
    except Exception as error:
        raise RuntimeError(
            "No se pudieron cargar los pesos ImageNet de MobileNetV2. "
            "Comprueba la conexión o descarga los pesos oficiales para este tamaño "
            "en otra máquina y usa --pesos-imagenet ARCHIVO. "
            f"Detalle: {error}"
        ) from error
    base.trainable = False
    aumento = keras.Sequential([
        keras.layers.RandomFlip("horizontal", seed=SEMILLA),
        keras.layers.RandomRotation(0.04, fill_mode="constant", fill_value=255, seed=SEMILLA + 1),
        keras.layers.RandomZoom(0.08, fill_mode="constant", fill_value=255, seed=SEMILLA + 2),
        keras.layers.RandomBrightness(0.08, value_range=(0, 255), seed=SEMILLA + 3),
    ], name="aumento_entrenamiento")
    entrada = keras.Input(shape=(tam, tam, 3), name="imagen_rgb")
    imagen = keras.applications.mobilenet_v2.preprocess_input(aumento(entrada))
    imagen = base(imagen, training=False)
    vector = keras.layers.GlobalAveragePooling2D()(imagen)
    vector = keras.layers.Dropout(0.3, seed=SEMILLA)(vector)
    salida = keras.layers.Dense(numero_clases, activation="softmax")(vector)
    return keras.Model(entrada, salida, name="clasificador_styles"), base


class MedirEpocas(tf.keras.callbacks.Callback):
    def __init__(self, fase, epocas, fase2):
        super().__init__()
        self.fase = fase
        self.epocas = epocas
        self.fase2 = fase2
        self.segundos = []

    def on_epoch_begin(self, epoch, logs=None):
        self.inicio = perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        duracion = perf_counter() - self.inicio
        self.segundos.append(duracion)
        print(f"Fase {self.fase}, época {epoch + 1}/{self.epocas} | {duracion:.1f} s | "
              f"exactitud {logs['accuracy']:.2%} | validación {logs['val_accuracy']:.2%} | "
              f"pérdida de validación {logs['val_loss']:.4f}", flush=True)
        if epoch == 0:
            if self.fase == 1:
                print(f"Proyección inicial: fase 1 ≈ {duracion * self.epocas / 60:.1f} min. "
                      f"A {duracion:.1f} s por época, ambas fases sumarían "
                      f"{duracion * (self.epocas + self.fase2) / 60:.1f} min. "
                      "El ajuste fino tiene un costo distinto.", flush=True)
            else:
                print(f"Proyección del ajuste fino: {duracion * self.epocas / 60:.1f} min.", flush=True)


def entrenar_fase(modelo, entrenamiento, validacion, epocas, fase, fase2, ruta):
    keras = tf.keras
    modelo.compile(
        optimizer=keras.optimizers.Adam(1e-3 if fase == 1 else 1e-5),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"],
    )
    reloj = MedirEpocas(fase, epocas, fase2)
    callbacks = [
        reloj,
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.3),
        keras.callbacks.ModelCheckpoint(ruta, monitor="val_loss", save_best_only=True),
    ]
    historial = modelo.fit(entrenamiento, validation_data=validacion, epochs=epocas,
                           callbacks=callbacks, shuffle=False, verbose=0).history
    return {"historial": historial, "segundos_epoca": reloj.segundos}


def proyectar_desde_rapido(tam, n_entrenamiento, n_validacion, epocas):
    if not RUTA_HISTORIAL.is_file():
        return
    previo = json.loads(RUTA_HISTORIAL.read_text(encoding="utf-8"))
    if not previo.get("rapido") or previo.get("tam_imagen") != tam:
        return
    base = previo["division"]
    lotes = lambda n: math.ceil(n / LOTE)
    factor = ((lotes(n_entrenamiento) + lotes(n_validacion))
              / (lotes(base["entrenamiento"]) + lotes(base["validacion"])))
    duraciones = [fase["segundos_epoca"][0] for fase in previo["fases"]]
    if len(duraciones) == 2:
        proyeccion = [duracion * factor * cantidad / 60 for duracion, cantidad in zip(duraciones, epocas)]
        print(f"Estimación previa desde una época real por fase del modo rápido: "
              f"{proyeccion[0]:.1f} min para fase 1 y {proyeccion[1]:.1f} min para fase 2 "
              f"({sum(proyeccion):.1f} min en total). Es una extrapolación por lotes.", flush=True)


def guardar_json(ruta, datos):
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def guardar_curvas(fases, ruta):
    figura, ejes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for eje, metrica, titulo in zip(ejes, ("accuracy", "loss"), ("Exactitud", "Pérdida")):
        for clave, etiqueta in ((metrica, "Entrenamiento"), (f"val_{metrica}", "Validación")):
            valores = [valor for fase in fases for valor in fase["historial"][clave]]
            eje.plot(range(1, len(valores) + 1), valores, "o-", label=etiqueta)
        if len(fases) == 2:
            eje.axvline(len(fases[0]["segundos_epoca"]) + 0.5, color="gray", linestyle="--", label="Ajuste fino")
        eje.set(title=titulo, xlabel="Época")
        eje.grid(alpha=0.25)
        eje.legend()
    figura.savefig(ruta, dpi=180)


def evaluar(modelo, dataset, datos_prueba, clases, carpeta):
    verdaderas, puntuaciones = [], []
    for imagenes, etiquetas in dataset:
        verdaderas.append(etiquetas.numpy())
        puntuaciones.append(modelo(imagenes, training=False).numpy())
    verdaderas = np.concatenate(verdaderas)
    puntuaciones = np.concatenate(puntuaciones)
    mejores = np.argsort(-puntuaciones, axis=1, kind="stable")[:, :3]
    predichas = mejores[:, 0]
    top1 = float(np.mean(predichas == verdaderas))
    top3 = float(np.mean(np.any(mejores == verdaderas[:, np.newaxis], axis=1)))
    nombres = [clase["en"] for clase in clases]
    detalle = classification_report(
        verdaderas, predichas, labels=np.arange(len(clases)), target_names=nombres,
        zero_division=0, output_dict=True,
    )
    encabezado = (f"Evaluación final sobre {len(verdaderas):,} imágenes de prueba\n"
                  f"Exactitud top-1: {top1:.2%}\nExactitud top-3: {top3:.2%}\n\n"
                  f"{'Clase (ES / EN)':<50} {'Precisión':>10} {'Exhaustividad':>14} {'F1':>8} {'Muestras':>9}")
    filas = [encabezado]
    for clase in clases:
        nombre = clase["en"]
        medidas = detalle[nombre]
        etiqueta = f"{clase['es']} / {nombre}"
        filas.append(f"{etiqueta:<50} {medidas['precision']:>10.4f} {medidas['recall']:>14.4f} "
                     f"{medidas['f1-score']:>8.4f} {int(medidas['support']):>9}")
    (carpeta / "styles_reporte.txt").write_text("\n".join(filas) + "\n", encoding="utf-8")
    print(f"Prueba final | Top-1: {top1:.2%} | Top-3: {top3:.2%}", flush=True)

    matriz = confusion_matrix(verdaderas, predichas, labels=np.arange(len(clases)))
    figura, eje = plt.subplots(figsize=(12, 10), layout="constrained")
    mapa = eje.imshow(matriz, cmap="Blues")
    eje.set(xticks=range(len(nombres)), yticks=range(len(nombres)), xticklabels=nombres,
            yticklabels=nombres, xlabel="Clase predicha", ylabel="Clase real", title="Matriz de confusión")
    eje.tick_params(axis="x", labelrotation=65)
    figura.colorbar(mapa, ax=eje, label="Imágenes")
    figura.savefig(carpeta / "styles_matriz_confusion.png", dpi=180)
    ejemplos = datos_prueba.sample(min(5, len(datos_prueba)), random_state=SEMILLA)
    return {"top_1": top1, "top_3": top3, "imagenes": len(verdaderas)}, [
        {"id": fila.id, "clase_real": fila.articleType} for fila in ejemplos.itertuples()
    ]


def ejecutar(args):
    tf.keras.utils.set_random_seed(SEMILLA)
    datos, clases = seleccionar_datos(args.min_muestras, args.max_muestras, args.rapido)
    tam = resolver_tamano(args.tam_imagen)
    entrenamiento, validacion, prueba = dividir(datos)
    epocas = (1, 1) if args.rapido else (args.epocas_fase1, args.epocas_fase2)
    if not args.rapido:
        proyectar_desde_rapido(tam, len(entrenamiento), len(validacion), epocas)
    aceleracion = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    print(f"Entrenamiento en {aceleracion}, {epocas[0]} + {epocas[1]} épocas como máximo.", flush=True)
    modelo, base = construir_modelo(tam, len(clases), args.pesos_imagenet)
    config = {
        "tam_imagen": tam, "color_relleno": list(COLOR_RELLENO),
        "version_preprocesamiento": VERSION_PREPROCESAMIENTO, "numero_clases": len(clases),
    }
    MODELOS.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="entrenamiento_styles_", dir=DATOS) as temporal:
        carpeta = Path(temporal)
        entrenar = construir_dataset(entrenamiento, tam, carpeta / "cache_train", entrenar=True)
        validar = construir_dataset(validacion, tam, carpeta / "cache_val")
        ruta_fase1, ruta_fase2 = carpeta / "fase1.keras", carpeta / "fase2.keras"
        fase1 = entrenar_fase(modelo, entrenar, validar, epocas[0], 1, epocas[1], ruta_fase1)
        fases, elegida = [fase1], 1
        if epocas[1]:
            base.trainable = True
            for capa in base.layers[:-30]:
                capa.trainable = False
            for capa in base.layers[-30:]:
                if isinstance(capa, tf.keras.layers.BatchNormalization):
                    capa.trainable = False
            fase2 = entrenar_fase(modelo, entrenar, validar, epocas[1], 2, 0, ruta_fase2)
            fases.append(fase2)
            if min(fase2["historial"]["val_loss"]) < min(fase1["historial"]["val_loss"]):
                elegida = 2
        ruta_mejor = ruta_fase1 if elegida == 1 else ruta_fase2
        print(f"Modelo elegido mediante pérdida de validación: fase {elegida}.", flush=True)
        final = tf.keras.models.load_model(ruta_mejor, compile=False)
        evaluar_prueba = construir_dataset(prueba, tam, None)
        metricas, ejemplos = evaluar(final, evaluar_prueba, prueba, clases, carpeta)
        guardar_json(carpeta / RUTA_CLASES.name, clases)
        guardar_json(carpeta / RUTA_CONFIG.name, config)
        guardar_json(carpeta / RUTA_HISTORIAL.name, {
            "semilla": SEMILLA, "rapido": args.rapido, "tam_imagen": tam,
            "numero_clases": len(clases), "imagenes_usadas": len(datos),
            "division": {"entrenamiento": len(entrenamiento), "validacion": len(validacion), "prueba": len(prueba)},
            "epocas_solicitadas": epocas, "fases": fases, "fase_elegida": elegida,
            "evaluacion_prueba": metricas, "ejemplos_prueba": ejemplos,
        })
        guardar_curvas(fases, carpeta / "styles_curvas.png")
        salidas = (RUTA_CLASES, RUTA_CONFIG, RUTA_HISTORIAL, RESULTADOS / "styles_curvas.png",
                   RESULTADOS / "styles_matriz_confusion.png", RESULTADOS / "styles_reporte.txt")
        for destino in salidas:
            (carpeta / destino.name).replace(destino)
            print(f"Guardado en {destino}")
        ruta_mejor.replace(RUTA_MODELO)
        print(f"Guardado en {RUTA_MODELO}", flush=True)
    if not args.sin_ventana:
        plt.show()
    plt.close("all")


def main():
    parser = argparse.ArgumentParser(description="Entrena MobileNetV2 para clasificar prendas del catálogo Styles.")
    parser.add_argument("--epocas-fase1", type=int, default=5, help="Épocas con la base congelada (por defecto 5).")
    parser.add_argument("--epocas-fase2", type=int, default=5, help="Épocas de ajuste fino. Usa 0 para omitirlo.")
    parser.add_argument("--min-muestras", type=int, default=400, help="Umbral de selección de cada clase.")
    parser.add_argument("--max-muestras", type=int, default=1500, help="Tope de muestreo por clase.")
    parser.add_argument("--tam-imagen", type=int, choices=TAMANOS, help="Tamaño cuadrado de entrada.")
    parser.add_argument("--pesos-imagenet", type=Path, help="Pesos oficiales locales para el tamaño elegido.")
    parser.add_argument("--rapido", action="store_true", help=f"Limita a {TOPE_RAPIDO} por clase y ejecuta 1 + 1 épocas.")
    parser.add_argument("--sin-ventana", action="store_true", help="Guarda las gráficas sin abrir Matplotlib.")
    args = parser.parse_args()
    if args.min_muestras < 10 or args.max_muestras < 10:
        parser.error("Usa al menos 10 muestras por clase para mantener las tres particiones estratificadas.")
    if args.epocas_fase1 < 1 or args.epocas_fase2 < 0:
        parser.error("La fase 1 necesita al menos una época. La fase 2 admite cero.")
    try:
        ejecutar(args)
    except (OSError, RuntimeError, ValueError, tf.errors.OpError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
