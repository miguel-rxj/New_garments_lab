import os
import re
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from operacion_03 import clasificacion, preprocesamiento
from operacion_04.clasificacion_styles import ClasificadorRopa
from operacion_04.datos_styles import RAIZ, RUTA_MODELO
from operacion_04.preprocesamiento_rgb import obtener_recuadro, preprocesar_rgb


video = import_module("operacion_03.03_prediccion_camara")
UMBRAL_PUNTUACION = video.UMBRAL_PUNTUACION
vista_espejo = video.vista_espejo
ESTILO_CONSOLA = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def imagen_rgb(frame):
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


class Inferencia:
    def __init__(self):
        self.cache = {}

    def cargar(self, nombre):
        ruta = RUTA_MODELO if nombre == "styles" else clasificacion.RUTA_MODELO
        if not ruta.is_file():
            raise FileNotFoundError(f"Falta {ruta.name}. Entrena el modelo desde la vista Entrenamiento.")
        estado = ruta.stat()
        firma = estado.st_mtime_ns, estado.st_size
        previo = self.cache.get(nombre)
        if previo is None or previo[0] != firma:
            modelo = ClasificadorRopa() if nombre == "styles" else clasificacion.cargar_modelo()
            self.cache[nombre] = firma, modelo
        return self.cache[nombre][1]

    def preparar(self, frame, nombre, *, desde_camara=False, clasificar=False):
        modelo = self.cargar(nombre) if clasificar else None
        resultados = []
        if nombre == "styles":
            entrada = preprocesar_rgb(frame, modelo.config if modelo is not None else None,
                                      recortar_recuadro=desde_camara)
            pixeles = np.rint(entrada[0]).astype(np.uint8)
            if clasificar:
                resultados = modelo.predecir_entrada(entrada)
        else:
            if desde_camara:
                x, y, lado = obtener_recuadro(frame)
                frame = frame[y:y + lado, x:x + lado]
            entrada = preprocesamiento.preprocesar(frame)
            pixeles = np.rint(entrada[0] * 255).astype(np.uint8)
            if clasificar:
                resultados = [(espanol, ingles, puntuacion)
                              for (ingles, espanol), puntuacion in clasificacion.predecir(modelo, entrada)]
        return Image.fromarray(pixeles), resultados


class Camara:
    def __init__(self):
        self.hilo = None
        self.parar = Event()
        self.ultimo = None
        self.error = None

    def activa(self):
        return self.hilo is not None and self.hilo.is_alive()

    def encender(self):
        if self.activa():
            return
        self.parar.clear()
        self.ultimo = self.error = None
        self.hilo = Thread(target=self.leer, name="lectura-camara", daemon=True)
        self.hilo.start()

    def apagar(self):
        self.parar.set()

    def leer(self):
        dispositivo = None
        try:
            dispositivo = video.abrir_camara()
            anterior, fps, numero = perf_counter(), 0.0, 0
            while not self.parar.is_set():
                frame = video.leer_frame(dispositivo)
                ahora = perf_counter()
                frecuencia = 1 / max(ahora - anterior, 0.001)
                fps = frecuencia if numero == 0 else 0.9 * fps + 0.1 * frecuencia
                numero += 1
                self.ultimo = numero, fps, frame
                anterior = ahora
        except (OSError, RuntimeError, cv2.error) as error:
            self.error = str(error)
        finally:
            if dispositivo is not None:
                dispositivo.release()


class Tarea:
    def __init__(self, script, argumentos):
        self.eventos = Queue()
        self.detenida = False
        entorno = os.environ.copy()
        entorno.update(PYTHONIOENCODING="utf-8", MPLBACKEND="Agg", NO_COLOR="1")
        oculto = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proceso = subprocess.Popen(
            [sys.executable, "-u", str(RAIZ / script), *map(str, argumentos)],
            cwd=RAIZ, env=entorno, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=oculto,
        )
        Thread(target=self.leer, name="salida-tarea", daemon=True).start()

    def leer(self):
        with self.proceso.stdout as salida:
            for linea in salida:
                texto = ESTILO_CONSOLA.sub("", linea).strip()
                if texto:
                    self.eventos.put(texto)
        self.eventos.put(self.proceso.wait())

    def novedades(self):
        for _ in range(250):
            try:
                yield self.eventos.get_nowait()
            except Empty:
                break

    def detener(self):
        if self.proceso.poll() is None:
            self.proceso.terminate()
            self.detenida = True
