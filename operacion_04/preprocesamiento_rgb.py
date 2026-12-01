import cv2
import numpy as np

from .datos_styles import leer_config


def obtener_recuadro(frame):
    alto, ancho = frame.shape[:2]
    lado = min(alto, ancho) * 3 // 5
    return (ancho - lado) // 2, (alto - lado) // 2, lado


def encuadrar_prenda(imagen, color):
    alto, ancho = imagen.shape[:2]
    bordes = np.concatenate((imagen[0], imagen[-1], imagen[:, 0], imagen[:, -1]))
    fondo = np.median(bordes, axis=0)
    distancia = np.max(np.abs(imagen.astype(np.float32) - fondo), axis=2).astype(np.uint8)
    if distancia.max() < 20:
        return imagen
    umbral, _ = cv2.threshold(distancia, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mascara = (distancia > max(18, umbral)).astype(np.uint8)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cantidad, etiquetas, regiones, _ = cv2.connectedComponentsWithStats(mascara)
    if cantidad < 2:
        return imagen
    principal = 1 + int(np.argmax(regiones[1:, cv2.CC_STAT_AREA]))
    x, y, ancho_prenda, alto_prenda, area = regiones[principal]
    if (not 0.015 * alto * ancho <= area <= 0.8 * alto * ancho
            or min(x, y, ancho - x - ancho_prenda, alto - y - alto_prenda) < 1):
        return imagen

    margen = max(1, round(0.05 * max(alto_prenda, ancho_prenda)))
    mascara = cv2.dilate((etiquetas == principal).astype(np.uint8), np.ones((3, 3), np.uint8))
    region_y = slice(max(0, y - margen), min(alto, y + alto_prenda + margen))
    region_x = slice(max(0, x - margen), min(ancho, x + ancho_prenda + margen))
    recorte = imagen[region_y, region_x].copy()
    recorte[mascara[region_y, region_x] == 0] = color
    return recorte


def preprocesar_rgb(frame_bgr, config=None, *, recortar_recuadro=True):
    """Prepara el recuadro de cámara o una foto de catálogo completa."""
    if (frame_bgr is None or frame_bgr.dtype != np.uint8 or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3
            or min(frame_bgr.shape[:2]) < 5):
        raise ValueError("Se necesita una imagen BGR de 8 bits de al menos 5 × 5 píxeles.")
    config = leer_config() if config is None else config
    tam = config["tam_imagen"]
    color = config["color_relleno"]
    imagen = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if recortar_recuadro:
        x, y, lado = obtener_recuadro(imagen)
        imagen = encuadrar_prenda(imagen[y:y + lado, x:x + lado], color)

    alto, ancho = imagen.shape[:2]
    escala = tam / max(alto, ancho)
    destino = max(1, round(ancho * escala)), max(1, round(alto * escala))
    interpolacion = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
    imagen = cv2.resize(imagen, destino, interpolation=interpolacion)
    ancho, alto = destino
    x, y = (tam - ancho) // 2, (tam - alto) // 2
    lienzo = np.full((1, tam, tam, 3), color, dtype=np.float32)
    lienzo[0, y:y + alto, x:x + ancho] = imagen
    return lienzo
