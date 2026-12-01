import json
from pathlib import Path

import numpy as np

from .datos_styles import RUTA_CLASES, RUTA_CONFIG, RUTA_MODELO, leer_config
from .preprocesamiento_rgb import preprocesar_rgb


class ClasificadorRopa:
    def __init__(self, ruta_modelo=RUTA_MODELO, ruta_clases=RUTA_CLASES):
        import keras

        ruta_modelo, ruta_clases = Path(ruta_modelo), Path(ruta_clases)
        self.config = leer_config(ruta_modelo.with_name(RUTA_CONFIG.name))
        self.clases = json.loads(ruta_clases.read_text(encoding="utf-8"))
        tam = self.config["tam_imagen"]
        numero = self.config["numero_clases"]
        if (not isinstance(self.clases, list) or len(self.clases) != numero
                or any(not isinstance(clase, dict)
                       or any(not isinstance(clase.get(idioma), str) or not clase[idioma].strip()
                              for idioma in ("es", "en"))
                       for clase in self.clases)
                or len({clase["en"] for clase in self.clases}) != numero):
            raise ValueError("El listado de clases de Styles es incompatible con la configuración.")
        self.modelo = keras.models.load_model(ruta_modelo, compile=False)
        if self.modelo.input_shape != (None, tam, tam, 3) or self.modelo.output_shape != (None, numero):
            raise ValueError("Las dimensiones del modelo Styles no coinciden con su configuración.")

    def predecir(self, frame_bgr, top_k=3, *, recortar_recuadro=True):
        entrada = preprocesar_rgb(frame_bgr, self.config, recortar_recuadro=recortar_recuadro)
        return self.predecir_entrada(entrada, top_k)

    def predecir_entrada(self, entrada, top_k=3):
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k debe ser un entero positivo.")
        puntuaciones = self.modelo(entrada, training=False).numpy()[0]
        indices = np.argsort(-puntuaciones, kind="stable")[:top_k]
        return [(self.clases[i]["es"], self.clases[i]["en"], float(puntuaciones[i])) for i in indices]
