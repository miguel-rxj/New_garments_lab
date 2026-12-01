import importlib
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


BIBLIOTECAS = {
    "tensorflow": "tensorflow",
    "keras": "keras",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "scikit-learn": "sklearn",
    "opencv-python": "cv2",
    "pandas": "pandas",
    "pytz": "pytz",
    "pillow": "PIL",
}
RAIZ = Path(__file__).resolve().parent
ENTORNO_ESPERADO = RAIZ / ".venv"


def main():
    print(f"Python {sys.version.split()[0]}")
    print(f"Intérprete: {sys.executable}")
    usa_venv = Path(sys.prefix).resolve() == ENTORNO_ESPERADO.resolve()
    if not usa_venv:
        print("Aviso: este intérprete no pertenece a la carpeta .venv del proyecto.")

    correcto = usa_venv
    for distribucion, modulo in BIBLIOTECAS.items():
        try:
            instalada = version(distribucion)
            biblioteca = importlib.import_module(modulo)
            print(f"{distribucion} {instalada} | import {modulo}: OK")
            if modulo == "keras":
                backend = biblioteca.backend.backend()
                print(f"Backend de Keras: {backend}")
                if backend != "tensorflow":
                    print("Configura KERAS_BACKEND=tensorflow antes de ejecutar el proyecto.")
                    correcto = False
        except PackageNotFoundError:
            print(f"Falta instalar {distribucion}.")
            correcto = False
        except Exception as error:
            print(f"Falló la importación de {modulo}: {error}")
            correcto = False

    for ruta, existe, accion in (
        ("datos/styles.csv", (RAIZ / "datos/styles.csv").is_file(), "Ejecuta 00_preparar_datos.py."),
        ("datos/images/", (RAIZ / "datos/images").is_dir(), "Ejecuta 00_preparar_datos.py."),
        ("modelos/styles_articletype.keras", (RAIZ / "modelos/styles_articletype.keras").is_file(),
         "Ejecuta 01_entrenar_styles.py."),
    ):
        print(f"{ruta}: OK" if existe else f"{ruta}: pendiente. {accion}")

    if correcto:
        print("Las dependencias y el entorno son compatibles con el proyecto.")
    return 0 if correcto else 1


if __name__ == "__main__":
    raise SystemExit(main())
