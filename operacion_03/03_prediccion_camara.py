import argparse
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from .clasificacion import cargar_modelo, predecir
    from .preprocesamiento import preprocesar
else:
    from clasificacion import cargar_modelo, predecir
    from preprocesamiento import preprocesar

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from operacion_04.clasificacion_styles import ClasificadorRopa
from operacion_04.datos_styles import RUTA_MODELO as RUTA_MODELO_STYLES
from operacion_04.preprocesamiento_rgb import obtener_recuadro


VENTANA = "Fashion MNIST - Camara"
VENTANA_STYLES = "Styles - Camara"
UMBRAL_PUNTUACION = 0.60


def abrir_camara():
    backends = (cv2.CAP_DSHOW, cv2.CAP_ANY) if sys.platform == "win32" else (cv2.CAP_ANY,)
    for backend in backends:
        try:
            camara = cv2.VideoCapture(0, backend)
        except cv2.error:
            continue
        try:
            if camara.isOpened():
                leer_frame(camara)
                return camara
        except (RuntimeError, cv2.error):
            pass
        camara.release()
    raise RuntimeError("No se pudo abrir o leer la cámara. Revisa los permisos de Windows "
                       "y cierra otras aplicaciones que la estén usando.")


def leer_frame(camara):
    exito, frame = camara.read()
    if not exito or frame is None or not frame.size:
        raise RuntimeError("No se pudo leer el video de la cámara.")
    return frame


def texto_opencv(texto):
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")


def dibujar_interfaz(frame, resultados, estado, fps, mensaje=""):
    pantalla = frame.copy()
    x, y, lado = obtener_recuadro(frame)
    blanco, amarillo = (255, 255, 255), (0, 220, 255)
    cabecera = [
        (f"{estado} | {fps:.1f} FPS", blanco),
        ("ESPACIO: captura | C: modo continuo | ESC/Q: salir", blanco),
    ]
    if mensaje:
        cabecera.append((mensaje, amarillo))
    pie = []
    for numero, (espanol, ingles, puntuacion) in enumerate(resultados, 1):
        nombre = f"{espanol} ({ingles})" if espanol != ingles else espanol
        pie.append((f"{numero}. {nombre} | {puntuacion:.1%}", blanco))
    if resultados and resultados[0][2] < UMBRAL_PUNTUACION:
        pie.append(("Puntuación baja", amarillo))
    alto, ancho = pantalla.shape[:2]
    for lineas, inicio, fin in ((cabecera, 0, y), (pie, y + lado, alto)):
        if not lineas or inicio == fin:
            continue
        paso = max(1, min(21, (fin - inicio) // len(lineas)))
        cv2.rectangle(pantalla, (0, inicio), (ancho, inicio + len(lineas) * paso), (0, 0, 0), -1)
        for indice, (texto, color) in enumerate(lineas, 1):
            cv2.putText(pantalla, texto_opencv(texto), (10, inicio + indice * paso - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, paso / 43, color, 1, cv2.LINE_AA)
    cv2.rectangle(pantalla, (x, y), (x + lado - 1, y + lado - 1), (0, 220, 0), 2)
    return pantalla


def mostrar_camara_styles(clasificador, cada):
    camara = abrir_camara()
    continuo, numero, fps = False, 0, 0.0
    resultados, mensaje = [], "Coloca la prenda dentro del recuadro"
    anterior = perf_counter()
    trabajo, captura_manual = None, None
    try:
        with ThreadPoolExecutor(max_workers=1) as ejecutor:
            while True:
                frame = leer_frame(camara)
                numero += 1
                ahora = perf_counter()
                fps = 0.90 * fps + 0.10 / max(ahora - anterior, 1e-6)
                anterior = ahora
                if trabajo is not None and trabajo.done():
                    try:
                        resultados, mensaje = trabajo.result(), ""
                    except (ValueError, cv2.error):
                        resultados, mensaje = [], "Ajusta el encuadre y vuelve a capturar"
                    trabajo = None
                estado = "CONTINUO" if continuo else "MANUAL"
                cv2.imshow(VENTANA_STYLES, dibujar_interfaz(frame, resultados, estado, fps, mensaje))
                tecla = cv2.waitKey(1) & 0xFF
                if (tecla in (27, ord("q"), ord("Q"))
                        or cv2.getWindowProperty(VENTANA_STYLES, cv2.WND_PROP_VISIBLE) < 1):
                    break
                if tecla in (ord("c"), ord("C")):
                    continuo = not continuo
                if tecla == ord(" "):
                    captura_manual = frame.copy()
                if trabajo is None:
                    if captura_manual is not None:
                        trabajo = ejecutor.submit(clasificador.predecir, captura_manual)
                        captura_manual = None
                    elif continuo and numero % cada == 0:
                        trabajo = ejecutor.submit(clasificador.predecir, frame.copy())
    finally:
        camara.release()
        cv2.destroyAllWindows()


def mostrar_camara(modelo):
    camara = cv2.VideoCapture(0)
    try:
        if not camara.isOpened():
            raise RuntimeError("No se pudo abrir la cámara. Revisa los permisos y si otra aplicación la está usando.")

        estado = "Coloca la prenda dentro del recuadro"
        vista = None
        color = (255, 255, 255)
        while True:
            exito, cuadro = camara.read()
            if not exito or cuadro is None:
                raise RuntimeError("No se pudo leer el video de la cámara.")

            alto, ancho = cuadro.shape[:2]
            lado = min(alto, ancho) * 3 // 5
            x, y = (ancho - lado) // 2, (alto - lado) // 2
            pantalla = cuadro.copy()
            cv2.rectangle(pantalla, (x, y), (x + lado - 1, y + lado - 1), (0, 220, 0), 2)
            cv2.rectangle(pantalla, (0, 0), (ancho, 60), (0, 0, 0), -1)
            cv2.putText(pantalla, "ESPACIO: clasificar | ESC o Q: salir", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(pantalla, estado, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            cv2.imshow(VENTANA, pantalla)
            if vista is not None:
                cv2.imshow("Entrada de 28 x 28", vista)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tecla == ord(" "):
                try:
                    # Usa el cuadro original para evitar que el recuadro altere la predicción.
                    entrada = preprocesar(cuadro[y:y + lado, x:x + lado])
                    (_, categoria), puntuacion = predecir(modelo, entrada)[0]
                    categoria = texto_opencv(categoria)
                    estado = f"{categoria} | Softmax {puntuacion:.1%}"
                    color = (255, 255, 255)
                    if puntuacion < UMBRAL_PUNTUACION:
                        estado += " | Puntuacion baja"
                        color = (0, 220, 255)
                    pixeles = np.round(entrada[0] * 255).astype(np.uint8)
                    vista = cv2.resize(pixeles, (168, 168), interpolation=cv2.INTER_NEAREST)
                except ValueError:
                    estado, color = "Aumenta el contraste y vuelve a capturar", (0, 220, 255)
                    if vista is not None:
                        vista = np.zeros_like(vista)
    finally:
        camara.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Clasifica prendas desde la cámara con Styles o Fashion MNIST.")
    parser.add_argument("--modelo", choices=("styles", "fashion_mnist"),
                        help="Usa Styles por defecto si ya está entrenado.")
    parser.add_argument("--cada", type=int, default=5, metavar="N",
                        help="Intervalo de fotogramas del modo continuo de Styles (por defecto 5).")
    args = parser.parse_args()
    if args.cada < 1:
        parser.error("--cada debe ser un entero positivo.")
    modelo = args.modelo
    if modelo is None:
        modelo = "styles" if RUTA_MODELO_STYLES.is_file() else "fashion_mnist"
        if modelo == "fashion_mnist":
            print("Styles aún no está entrenado. Se usará Fashion MNIST.")
    try:
        if modelo == "styles":
            if not RUTA_MODELO_STYLES.is_file():
                raise FileNotFoundError("Falta modelos/styles_articletype.keras. Ejecuta 01_entrenar_styles.py.")
            mostrar_camara_styles(ClasificadorRopa(), args.cada)
        else:
            mostrar_camara(cargar_modelo())
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
