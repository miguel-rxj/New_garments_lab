import json
from pathlib import Path


RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos"
EXTRACCION_PENDIENTE = DATOS / ".extraccion_styles_pendiente"
MODELOS = RAIZ / "modelos"
RESULTADOS = RAIZ / "resultados"
SEMILLA = 42
TAMANOS = (96, 128, 160, 192, 224)
VERSION_PREPROCESAMIENTO = 1
RUTA_MODELO = MODELOS / "styles_articletype.keras"
RUTA_CLASES = MODELOS / "styles_clases.json"
RUTA_CONFIG = MODELOS / "styles_config.json"
COLOR_RELLENO = (255, 255, 255)


def leer_config(ruta=RUTA_CONFIG):
    config = json.loads(ruta.read_text(encoding="utf-8"))
    if (not isinstance(config, dict) or config.get("tam_imagen") not in TAMANOS
            or config.get("color_relleno") != list(COLOR_RELLENO)
            or config.get("version_preprocesamiento") != VERSION_PREPROCESAMIENTO
            or not isinstance(config.get("numero_clases"), int)
            or config["numero_clases"] < 2):
        raise ValueError(f"Configuración de Styles incompleta o incompatible: {ruta}")
    return config
