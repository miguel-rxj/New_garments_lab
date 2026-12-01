import argparse
import csv
import io
import json
import shutil
import stat
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
import pandas as pd

from datos_styles import DATOS, EXTRACCION_PENDIENTE, RAIZ, RESULTADOS, SEMILLA


def localizar_zip(ruta):
    opciones = (ruta,) if ruta else (
        RAIZ / "archive.zip", DATOS / "archive.zip", Path.home() / "Downloads/archive.zip",
    )
    for opcion in opciones:
        if opcion.is_file():
            return opcion
    raise FileNotFoundError("Coloca archive.zip en la raíz del proyecto o en datos/, o indica --zip RUTA.")


def inventario(zip_datos):
    archivos = {}
    rutas = set()
    for entrada in zip_datos.infolist():
        nombre = entrada.filename.rstrip("/")
        partes = nombre.split("/")
        ruta = PurePosixPath(nombre)
        if (any(not parte or parte in (".", "..") or parte.endswith((" ", "."))
                or PureWindowsPath(parte).is_reserved() for parte in partes)
                or any(letra in nombre for letra in '\\:<>|?*"')
                or any(ord(letra) < 32 for letra in nombre)
                or entrada.orig_filename != entrada.filename
                or stat.S_ISLNK(entrada.external_attr >> 16)):
            raise ValueError(f"Ruta insegura en el ZIP: {entrada.orig_filename!r}")
        clave = nombre.casefold()
        if clave in rutas:
            raise ValueError(f"Ruta duplicada en el ZIP: {nombre}")
        rutas.add(clave)
        if not entrada.is_dir():
            archivos[ruta] = entrada
    return archivos


def leer_csv(origen):
    return pd.read_csv(origen, on_bad_lines="skip", index_col=False, dtype={"id": "string"})


def elegir_conjunto(zip_datos, archivos):
    conjuntos = {}
    for ruta in archivos:
        if ruta.name != "styles.csv":
            continue
        carpeta = ruta.parent / "images"
        imagenes = {archivo.name: entrada for archivo, entrada in archivos.items()
                    if archivo.parent == carpeta and archivo.suffix.lower() == ".jpg"}
        if imagenes:
            conjuntos[ruta] = imagenes
    if not conjuntos:
        raise ValueError("El ZIP debe contener styles.csv junto a una carpeta images/ con archivos JPG.")

    principal = min(conjuntos, key=lambda ruta: (
        "myntradataset" in [parte.lower() for parte in ruta.parts], len(ruta.parts), str(ruta),
    ))
    imagenes = conjuntos[principal]
    contenido = zip_datos.read(archivos[principal])
    filas = len(leer_csv(io.BytesIO(contenido)))
    firma = {nombre: (entrada.file_size, entrada.CRC) for nombre, entrada in imagenes.items()}
    for ruta, otras in conjuntos.items():
        if ruta == principal:
            continue
        otro_csv = zip_datos.read(archivos[ruta])
        otras_filas = len(leer_csv(io.BytesIO(otro_csv))) if otro_csv != contenido else filas
        otra_firma = {nombre: (entrada.file_size, entrada.CRC) for nombre, entrada in otras.items()}
        print(f"{principal}: {filas:,} filas y {len(imagenes):,} JPG. "
              f"{ruta}: {otras_filas:,} filas y {len(otras):,} JPG.")
        if otro_csv != contenido or firma != otra_firma:
            comunes = firma.keys() & otra_firma.keys()
            distintas = sum(firma[nombre] != otra_firma[nombre] for nombre in comunes)
            raise ValueError(f"{ruta.parent} contiene una variante del dataset. "
                             f"CSV distinto: {otro_csv != contenido}. "
                             f"JPG exclusivos de la variante: {len(otra_firma.keys() - firma.keys()):,}. "
                             f"JPG exclusivos del principal: {len(firma.keys() - otra_firma.keys()):,}. "
                             f"JPG compartidos con distinto contenido: {distintas:,}. "
                             "Confirma qué variante quieres usar antes de continuar.")
        print(f"{ruta.parent} es una copia. Se omitirá.")
    for ruta in archivos:
        if "myntradataset" in (parte.lower() for parte in ruta.parts[:-1]):
            conocido = ruta in conjuntos or any(
                ruta.parent == csv.parent / "images" and ruta.name in jpg
                for csv, jpg in conjuntos.items()
            )
            if not conocido:
                raise ValueError(f"myntradataset contiene un archivo adicional ({ruta}). "
                                 "Confirma qué variante quieres usar antes de continuar.")
    return archivos[principal], imagenes


def extraer(zip_ruta):
    DATOS.mkdir(exist_ok=True)
    with ZipFile(zip_ruta) as zip_datos:
        entrada_csv, imagenes = elegir_conjunto(zip_datos, inventario(zip_datos))
        jpg, destino_csv = DATOS / "images", DATOS / "styles.csv"
        inventario_jpg = DATOS / "styles_jpg.txt"
        for destino in (jpg, destino_csv, inventario_jpg, EXTRACCION_PENDIENTE):
            if destino.is_symlink() or destino.is_junction():
                raise ValueError(f"Se esperaba una ruta local ordinaria: {destino}")
        anteriores = inventario_jpg.read_text(encoding="utf-8").splitlines() if inventario_jpg.is_file() else []
        EXTRACCION_PENDIENTE.touch()
        jpg.mkdir(exist_ok=True)
        for indice, (nombre, entrada) in enumerate(imagenes.items(), 1):
            ruta = jpg / nombre
            if ruta.is_symlink() or ruta.is_junction():
                raise ValueError(f"Se esperaba un JPG local ordinario: {ruta}")
            with zip_datos.open(entrada) as origen, ruta.open("wb") as destino:
                shutil.copyfileobj(origen, destino)
            if indice % 5000 == 0 or indice == len(imagenes):
                print(f"Imágenes extraídas: {indice:,}/{len(imagenes):,}", flush=True)
        for nombre in anteriores:
            if (nombre not in imagenes and nombre.isascii() and nombre.removesuffix(".jpg").isdigit()
                    and nombre.endswith(".jpg")):
                (jpg / nombre).unlink(missing_ok=True)
        destino_csv.write_bytes(zip_datos.read(entrada_csv))
        inventario_jpg.write_text("\n".join(imagenes) + "\n", encoding="utf-8")


def medir_y_validar():
    ruta_csv = DATOS / "styles.csv"
    tabla = leer_csv(ruta_csv)
    with ruta_csv.open(encoding="utf-8-sig", newline="") as archivo:
        registros = csv.reader(archivo)
        next(registros, None)
        filas_omitidas = sum(bool(fila) for fila in registros) - len(tabla)
    requeridas = {"id", "masterCategory", "articleType"}
    if not requeridas <= set(tabla.columns):
        raise ValueError(f"Faltan columnas en styles.csv: {', '.join(sorted(requeridas - set(tabla.columns)))}")
    imagenes = {ruta.stem: ruta for ruta in sorted((DATOS / "images").glob("*.jpg")) if ruta.is_file()}
    ids_validos = tabla["id"].str.fullmatch(r"[0-9]+", na=False)
    ids = set(tabla.loc[ids_validos, "id"])
    presentes = tabla["id"].isin(imagenes) & ids_validos
    dimensiones = {}
    for indice, identificador in enumerate(sorted(ids & imagenes.keys()), 1):
        try:
            imagen = cv2.imdecode(np.frombuffer(imagenes[identificador].read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            imagen = None
        if imagen is not None:
            alto, ancho = imagen.shape[:2]
            dimensiones[identificador] = ancho, alto
        if indice % 10000 == 0:
            print(f"JPG comprobados: {indice:,}", flush=True)

    legibles = tabla["id"].isin(dimensiones)
    validas = tabla.loc[legibles].copy()
    if len(dimensiones) < 300:
        raise ValueError(f"Solo hay {len(dimensiones)} JPG legibles con fila. Se requieren 300 para medir.")
    descartes = {
        "id_invalido": int((~ids_validos).sum()),
        "sin_jpg": int((ids_validos & ~presentes).sum()),
        "jpg_ilegible": int((presentes & ~legibles).sum()),
    }
    print(f"Filas CSV leídas: {len(tabla):,} | omitidas al parsear: {filas_omitidas:,} | "
          f"JPG encontrados: {len(imagenes):,}")
    print(f"IDs del CSV sin imagen: {len(ids - imagenes.keys()):,} | JPG sin fila: {len(imagenes.keys() - ids):,}")
    print(f"Filas conservadas: {len(validas):,} | descartadas: {sum(descartes.values()):,} | {descartes}")

    muestra = np.random.default_rng(SEMILLA).choice(list(dimensiones), size=300, replace=False)
    medidas = np.array([dimensiones[identificador] for identificador in muestra])
    largos = medidas.max(axis=1)
    estadisticas = {
        "muestra": len(muestra), "semilla": SEMILLA, "filas_csv": len(tabla),
        "filas_csv_omitidas_al_parsear": filas_omitidas,
        "jpg_encontrados": len(imagenes), "ids_sin_jpg": len(ids - imagenes.keys()),
        "jpg_sin_fila": len(imagenes.keys() - ids), "filas_validas": len(validas),
        "descartes": descartes, "minimo_ancho_alto": medidas.min(axis=0).tolist(),
        "mediana_ancho_alto": np.median(medidas, axis=0).tolist(),
        "maximo_ancho_alto": medidas.max(axis=0).tolist(),
        "minimo_lado_mayor": int(largos.min()), "mediana_lado_mayor": float(np.median(largos)),
        "maximo_lado_mayor": int(largos.max()),
    }
    validas.to_csv(DATOS / "styles_validas.csv", index=False)
    RESULTADOS.mkdir(exist_ok=True)
    informe = json.dumps(estadisticas, ensure_ascii=False, indent=2)
    (RESULTADOS / "styles_resolucion.txt").write_text(informe + "\n", encoding="utf-8")
    print(informe)


def main():
    parser = argparse.ArgumentParser(description="Extrae y verifica el catálogo de prendas.")
    parser.add_argument("--zip", type=Path, help="Ruta al archivo archive.zip.")
    parser.add_argument("--forzar", action="store_true", help="Vuelve a extraer el catálogo.")
    argumentos = parser.parse_args()
    try:
        for ruta in (DATOS, DATOS / "styles_validas.csv"):
            if ruta.is_symlink() or ruta.is_junction():
                raise ValueError(f"Se esperaba una ruta local ordinaria: {ruta}")
        extraido = ((DATOS / "styles.csv").is_file() and (DATOS / "images").is_dir()
                    and not EXTRACCION_PENDIENTE.exists())
        if argumentos.forzar or not extraido:
            ruta = localizar_zip(argumentos.zip)
            print(f"Preparando {ruta}", flush=True)
            extraer(ruta)
        else:
            print("El catálogo ya está extraído. Usa --forzar para reemplazar la extracción.")
        medir_y_validar()
        EXTRACCION_PENDIENTE.unlink(missing_ok=True)
    except (BadZipFile, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
