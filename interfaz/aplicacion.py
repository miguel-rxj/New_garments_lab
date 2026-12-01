import json
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from tkinter import ttk

import cv2
from PIL import Image, ImageOps

from operacion_03.preprocesamiento import leer_imagen
from operacion_04.datos_styles import RESULTADOS, RUTA_MODELO, TAMANOS
from operacion_04.preprocesamiento_rgb import obtener_recuadro

from .componentes import (
    ACTIVO, BORDE, CAMPO, FONDO, SUPERFICIE, TEXTO, Boton, Visor, barra_oscura, configurar_estilo,
)
from .dialogos import confirmar, seleccionar_archivo
from .servicios import Camara, Inferencia, Tarea, UMBRAL_PUNTUACION, imagen_rgb


MODELOS = {"Styles": "styles", "Fashion MNIST": "fashion_mnist"}
ARCHIVOS = {
    "Curvas de Styles": "styles_curvas.png",
    "Matriz de confusión": "styles_matriz_confusion.png",
    "Reporte de Styles": "styles_reporte.txt",
    "Historial de Styles": "styles_historial.json",
    "Clases de Styles": "styles_distribucion_clases.csv",
    "Resolución del catálogo": "styles_resolucion.txt",
    "Curvas de Fashion MNIST": "fashion_mnist_entrenamiento.png",
    "Historial de Fashion MNIST": "fashion_mnist_historial.json",
    "Muestra de Fashion MNIST": "fashion_mnist_muestra.png",
    "Regresión lineal": "regresion_lineal.png",
}


class Aplicacion:
    def __init__(self, raiz):
        self.raiz = raiz
        self.raiz.title("Laboratorio de prendas")
        ancho = max(990, min(1180, raiz.winfo_screenwidth() - 56))
        alto = max(680, min(780, raiz.winfo_screenheight() - 88))
        self.raiz.geometry(f"{ancho}x{alto}")
        self.raiz.minsize(990, 680)
        self.raiz.configure(bg=FONDO)
        self.fuentes = configurar_estilo(raiz)
        self.camara = Camara()
        self.inferencia = Inferencia()
        self.ejecutor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inferencia")
        self.temporal = TemporaryDirectory(prefix="laboratorio_prendas_")
        self.muestra = Path(self.temporal.name) / ARCHIVOS["Muestra de Fashion MNIST"]
        self.carpeta_archivos = Path.cwd()
        self.modelo = tk.StringVar(value="Styles" if RUTA_MODELO.is_file() else "Fashion MNIST")
        self.cada = tk.StringVar(value="5")
        self.vista = None
        self.camara_solicitada = self.continuo = False
        self.numero_frame = self.ultima_prediccion = 0
        self.frame = self.foto = self.futuro = self.captura_pendiente = None
        self.revisiones = {"Cámara": 0, "Imagen": 0}
        self.tarea = self.resultado_tarea = None
        self.cerrando = False
        self.construir()
        self.modelo.trace_add("write", self.cambio_modelo)
        self.mostrar_vista("Cámara")
        raiz.bind("<space>", self.atajo_captura)
        raiz.bind("<KeyPress>", self.atajo_tecla)
        raiz.bind("<Escape>", lambda _: self.cerrar())
        raiz.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.reloj = raiz.after(33, self.actualizar)

    def etiqueta(self, padre, texto="", estilo="normal", *, fondo=None, **opciones):
        return tk.Label(padre, text=texto, font=self.fuentes[estilo], fg=TEXTO,
                        bg=fondo or padre.cget("bg"), anchor="w", justify="left", **opciones)

    def boton(self, padre, texto, accion, **opciones):
        return Boton(padre, texto, accion, self.fuentes["normal"], fondo=padre.cget("bg"), **opciones)

    def divisor(self, padre, **opciones):
        tk.Frame(padre, bg=BORDE, height=1).pack(fill="x", **opciones)

    def construir(self):
        lateral = tk.Frame(self.raiz, bg=SUPERFICIE, width=193)
        lateral.pack(side="left", fill="y")
        lateral.pack_propagate(False)
        marca = tk.Frame(lateral, bg=SUPERFICIE)
        marca.pack(fill="x", padx=22, pady=(34, 32))
        self.etiqueta(marca, "Laboratorio", "marca").pack(fill="x")
        self.etiqueta(marca, "Clasificación de prendas", "pequena").pack(fill="x", pady=(3, 0))
        self.nav = {}
        for nombre in ("Cámara", "Imagen", "Entrenamiento", "Resultados"):
            boton = self.boton(lateral, nombre, lambda n=nombre: self.mostrar_vista(n))
            boton.pack(fill="x", padx=17, pady=(0, 9))
            self.nav[nombre] = boton
        self.etiqueta(lateral, "RedNeuronal_PY_TF", "pequena").pack(side="bottom", padx=22, pady=24)
        tk.Frame(self.raiz, bg=BORDE, width=1).pack(side="left", fill="y")
        self.contenido = tk.Frame(self.raiz, bg=FONDO)
        self.contenido.pack(fill="both", expand=True)
        self.paginas = {}
        self.prediccion = {}
        self.crear_camara()
        self.crear_imagen()
        self.crear_entrenamiento()
        self.crear_resultados()

    def pagina(self, nombre, descripcion):
        pagina = tk.Frame(self.contenido, bg=FONDO, padx=34, pady=26)
        self.paginas[nombre] = pagina
        self.etiqueta(pagina, nombre, "titulo").pack(fill="x")
        self.etiqueta(pagina, descripcion).pack(fill="x", pady=(1, 20))
        return pagina

    def mostrar_vista(self, nombre):
        if self.vista == nombre:
            return
        if self.vista == "Cámara":
            self.apagar_camara()
        if self.vista:
            self.paginas[self.vista].pack_forget()
        self.vista = nombre
        self.paginas[nombre].pack(fill="both", expand=True)
        for clave, boton in self.nav.items():
            boton.cambiar(principal=clave == nombre)

    def selector_modelo(self, padre):
        fila = tk.Frame(padre, bg=FONDO)
        fila.pack(fill="x", pady=(0, 15))
        self.etiqueta(fila, "Modelo", "normal").pack(side="left", padx=(0, 10))
        selector = ttk.Combobox(fila, textvariable=self.modelo, values=list(MODELOS), state="readonly", width=18)
        selector.pack(side="left")
        return fila

    def dividir(self, padre):
        cuerpo = tk.Frame(padre, bg=FONDO)
        cuerpo.pack(fill="both", expand=True)
        cuerpo.columnconfigure(0, weight=1)
        cuerpo.columnconfigure(1, minsize=255)
        cuerpo.rowconfigure(0, weight=1)
        izquierda = tk.Frame(cuerpo, bg=FONDO)
        izquierda.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        derecha = tk.Frame(cuerpo, bg=FONDO, padx=15, pady=14, highlightbackground=BORDE, highlightthickness=1)
        derecha.grid(row=0, column=1, sticky="nsew")
        return izquierda, derecha

    def panel_predicciones(self, padre, vista):
        self.etiqueta(padre, "Predicciones", "seccion").pack(fill="x")
        estado = self.etiqueta(padre, "Sin predicciones", wraplength=220)
        estado.pack(fill="x", pady=(4, 10))
        filas = []
        for _ in range(3):
            fila = tk.Frame(padre, bg=FONDO, pady=5)
            nombres = tk.Frame(fila, bg=FONDO)
            nombres.pack(side="left", fill="x", expand=True)
            nombre = self.etiqueta(nombres, "", "normal", wraplength=153)
            nombre.pack(fill="x")
            original = self.etiqueta(nombres, "", "pequena", wraplength=153)
            original.pack(fill="x")
            puntuacion = self.etiqueta(fila, "", "numero")
            puntuacion.pack(side="right")
            filas.append((fila, nombre, original, puntuacion))
        self.divisor(padre, pady=(9, 13))
        separador = padre.winfo_children()[-1]
        self.etiqueta(padre, "Entrada del modelo", "seccion").pack(fill="x", pady=(0, 8))
        entrada = Visor(padre, self.fuentes, alto=108, fondo=SUPERFICIE)
        entrada.pack(fill="x")
        entrada.mostrar(mensaje="Sin imagen procesada")
        self.prediccion[vista] = estado, filas, separador, entrada

    def actualizar_predicciones(self, vista, imagen=None, resultados=(), mensaje=None):
        estado, filas, separador, entrada = self.prediccion[vista]
        if mensaje is None:
            if resultados:
                mensaje = "Puntuación baja" if resultados[0][2] < UMBRAL_PUNTUACION else "Tres mejores resultados"
            else:
                mensaje = "Preprocesamiento listo" if imagen is not None else "Sin predicciones"
        estado.configure(text=mensaje)
        for indice, (fila, nombre, original, puntuacion) in enumerate(filas):
            fila.pack_forget()
            if indice < len(resultados):
                es, en, score = resultados[indice]
                nombre.configure(text=es)
                original.configure(text=en if en != es else "")
                puntuacion.configure(text=f"{score:.1%}".replace(".", ","))
                fila.pack(fill="x", before=separador)
        entrada.mostrar(imagen, "Sin imagen procesada")

    def crear_camara(self):
        pagina = self.pagina("Cámara", "Coloca la prenda dentro del recuadro para clasificarla.")
        fila = self.selector_modelo(pagina)
        self.etiqueta(fila, "Intervalo de fotogramas").pack(side="left", padx=(22, 8))
        validar = self.raiz.register(lambda valor: not valor or (valor.isascii() and valor.isdecimal() and int(valor) > 0))
        ttk.Combobox(fila, textvariable=self.cada, values=("1", "3", "5", "10", "15", "30"), width=5,
                     validate="key", validatecommand=(validar, "%P")).pack(side="left")
        self.etiqueta(pagina, "Espacio  Capturar     C  Continuo     Esc / Q  Salir", "pequena").pack(side="bottom", anchor="w", pady=(14, 0))
        area, panel = self.dividir(pagina)
        controles = tk.Frame(area, bg=FONDO)
        controles.pack(side="bottom", fill="x", pady=(14, 0))
        self.boton_camara = self.boton(controles, "Encender cámara", self.alternar_camara, ancho=152, principal=True)
        self.boton_captura = self.boton(controles, "Capturar", self.capturar)
        self.boton_continuo = self.boton(controles, "Modo continuo", self.alternar_continuo, ancho=140)
        for boton in (self.boton_camara, self.boton_captura, self.boton_continuo):
            boton.pack(side="left", padx=(0, 8))
        linea = tk.Frame(area, bg=FONDO)
        linea.pack(fill="x", pady=(0, 9))
        self.etiqueta(linea, "Vista en directo", "seccion").pack(side="left")
        self.fps = self.etiqueta(linea, "Manual", "pequena")
        self.fps.pack(side="right")
        self.visor_camara = Visor(area, self.fuentes)
        self.visor_camara.pack(fill="both", expand=True)
        self.visor_camara.mostrar(mensaje="Cámara apagada")
        self.panel_predicciones(panel, "Cámara")
        self.controles_camara()

    def crear_imagen(self):
        pagina = self.pagina("Imagen", "Examina una imagen local y compara su entrada con la original.")
        self.selector_modelo(pagina)
        area, panel = self.dividir(pagina)
        controles = tk.Frame(area, bg=FONDO)
        controles.pack(side="bottom", fill="x", pady=(14, 0))
        self.boton(controles, "Abrir imagen", self.abrir_imagen, principal=True).pack(side="left", padx=(0, 8))
        self.boton_procesar = self.boton(controles, "Preprocesar", lambda: self.analizar_foto(False))
        self.boton_imagen = self.boton(controles, "Clasificar", lambda: self.analizar_foto(True))
        for boton in (self.boton_procesar, self.boton_imagen):
            boton.pack(side="left", padx=(0, 8))
            boton.cambiar(habilitado=False)
        self.nombre_foto = self.etiqueta(area, "Imagen original", "seccion")
        self.nombre_foto.pack(fill="x", pady=(0, 9))
        self.visor_foto = Visor(area, self.fuentes, fondo=SUPERFICIE)
        self.visor_foto.pack(fill="both", expand=True)
        self.visor_foto.mostrar(mensaje="Selecciona una imagen")
        self.panel_predicciones(panel, "Imagen")

    def controles_camara(self):
        self.boton_camara.cambiar(texto="Apagar cámara" if self.camara_solicitada else "Encender cámara",
                                 habilitado=self.camara_solicitada or not self.camara.activa())
        listo = self.frame is not None and self.camara_solicitada
        self.boton_captura.cambiar(habilitado=listo)
        self.boton_continuo.cambiar(texto="Volver a manual" if self.continuo else "Modo continuo",
                                   habilitado=listo, principal=self.continuo)

    def alternar_camara(self):
        self.visor_camara.focus_set()
        if self.camara_solicitada:
            self.apagar_camara()
        elif not self.camara.activa():
            self.camara_solicitada = True
            self.visor_camara.mostrar(mensaje="Abriendo cámara…")
            self.camara.encender()
            self.controles_camara()

    def apagar_camara(self, mensaje="Cámara apagada"):
        if not self.camara_solicitada:
            return
        self.camara.apagar()
        self.camara_solicitada = self.continuo = False
        self.frame = self.captura_pendiente = None
        self.numero_frame = self.ultima_prediccion = 0
        self.revisiones["Cámara"] += 1
        self.visor_camara.mostrar(mensaje=mensaje)
        self.fps.configure(text="Manual")
        self.actualizar_predicciones("Cámara")
        self.controles_camara()

    def alternar_continuo(self):
        self.visor_camara.focus_set()
        if self.frame is not None:
            self.continuo = not self.continuo
            self.controles_camara()

    def capturar(self):
        self.visor_camara.focus_set()
        if self.frame is not None:
            self.captura_pendiente = self.numero_frame, self.frame

    def opciones_foto(self):
        for boton in (self.boton_procesar, self.boton_imagen):
            boton.cambiar(habilitado=self.foto is not None and self.futuro is None)

    def abrir_imagen(self):
        ruta = self.elegir_ruta("Abrir imagen", ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"))
        if ruta:
            try:
                foto = leer_imagen(ruta)
            except (OSError, ValueError, cv2.error) as error:
                self.actualizar_predicciones("Imagen", mensaje=str(error))
                return
            self.foto = foto
            self.revisiones["Imagen"] += 1
            self.nombre_foto.configure(text=ruta.name)
            self.visor_foto.mostrar(imagen_rgb(foto))
            self.actualizar_predicciones("Imagen")
            self.opciones_foto()

    def analizar_foto(self, clasificar):
        if self.foto is not None and self.futuro is None:
            self.solicitar_inferencia("Imagen", self.foto, clasificar)

    def cambio_modelo(self, *_):
        self.captura_pendiente = None
        for vista in self.revisiones:
            self.revisiones[vista] += 1
            self.actualizar_predicciones(vista)

    def solicitar_inferencia(self, vista, frame, clasificar):
        if vista != "Cámara" or not self.continuo:
            self.actualizar_predicciones(vista, mensaje="Procesando…")
        futuro = self.ejecutor.submit(self.inferencia.preparar, frame, MODELOS[self.modelo.get()],
                                      desde_camara=vista == "Cámara", clasificar=clasificar)
        self.futuro = futuro, vista, self.revisiones[vista]
        self.controles_camara()
        self.opciones_foto()

    def recoger_inferencia(self):
        if self.futuro is None or not self.futuro[0].done():
            return
        futuro, vista, revision = self.futuro
        self.futuro = None
        if self.revisiones[vista] == revision:
            try:
                imagen, resultados = futuro.result()
            except Exception as error:
                self.actualizar_predicciones(vista, mensaje=str(error))
                if vista == "Cámara" and self.continuo:
                    self.continuo = False
            else:
                self.actualizar_predicciones(vista, imagen, resultados)
        self.controles_camara()
        self.opciones_foto()

    def actualizar_camara(self):
        if not self.camara_solicitada:
            if not self.camara.activa() and not self.boton_camara.habilitado:
                self.controles_camara()
            return
        if self.camara.error is not None:
            self.apagar_camara(self.camara.error)
            return
        muestra = self.camara.ultimo
        if muestra is None:
            return
        numero, fps, frame = muestra
        modo = "Continuo" if self.continuo else "Manual"
        self.fps.configure(text=f"{modo}  ·  {fps:.1f} FPS".replace(".", ","))
        if numero != self.numero_frame:
            primera = self.frame is None
            self.numero_frame, self.frame = numero, frame
            self.visor_camara.mostrar(imagen_rgb(frame), recuadro=obtener_recuadro(frame))
            if primera:
                self.controles_camara()
        if self.futuro is not None:
            return
        if self.captura_pendiente is not None:
            self.ultima_prediccion, captura = self.captura_pendiente
            self.captura_pendiente = None
            self.solicitar_inferencia("Cámara", captura, True)
        elif self.continuo and numero - self.ultima_prediccion >= int(self.cada.get() or "5"):
            self.ultima_prediccion = numero
            self.solicitar_inferencia("Cámara", frame, True)

    def atajo_captura(self, evento):
        if self.vista == "Cámara" and not isinstance(evento.widget, ttk.Combobox):
            self.capturar()
            return "break"

    def atajo_tecla(self, evento):
        if self.vista == "Cámara" and not isinstance(evento.widget, ttk.Combobox):
            if evento.char.lower() == "c":
                self.alternar_continuo()
            if evento.char.lower() == "q":
                self.cerrar()

    def crear_texto(self, padre, *, alto=8):
        caja = tk.Frame(padre, bg=BORDE, padx=1, pady=1)
        texto = tk.Text(caja, height=alto, width=30, wrap="word", font=self.fuentes["codigo"],
                        bg=SUPERFICIE, fg=TEXTO, insertbackground=TEXTO, selectbackground=ACTIVO,
                        selectforeground=TEXTO, relief="flat", bd=0, padx=12, pady=10, state="disabled")
        barra_oscura(caja, texto)
        texto.pack(side="left", fill="both", expand=True)
        return caja, texto

    def crear_entrenamiento(self):
        pagina = self.pagina("Entrenamiento", "Prepara datos, entrena los modelos o ejecuta los ejercicios del proyecto.")
        tabs = tk.Frame(pagina, bg=FONDO)
        tabs.pack(fill="x", pady=(0, 13))
        self.forms, self.tabs = {}, {}
        for nombre in ("Styles", "Fashion MNIST", "Regresión y entorno"):
            tab = self.boton(tabs, nombre, lambda n=nombre: self.mostrar_formulario(n))
            tab.pack(side="left", padx=(0, 8))
            self.tabs[nombre] = tab
        self.formulario = tk.Frame(pagina, bg=FONDO)
        self.formulario.pack(fill="x", pady=(0, 14))
        for nombre in self.tabs:
            self.forms[nombre] = tk.Frame(self.formulario, bg=FONDO)
        self.crear_formulario_styles()
        mnist = self.forms["Fashion MNIST"]
        self.boton(mnist, "Explorar dataset", self.explorar).pack(side="left", padx=(0, 8))
        self.boton(mnist, "Entrenar", lambda: self.lanzar(
            "operacion_01/02_red_neuronal.py", ("--sin-ventana",), "Curvas de Fashion MNIST"),
            principal=True).pack(side="left", padx=(0, 8))
        self.boton(mnist, "Entrenar con validación independiente", lambda: self.lanzar(
            "operacion_01/02_red_neuronal.py", ("--validacion-independiente", "--sin-ventana"),
            "Curvas de Fashion MNIST")).pack(side="left")
        utilidades = self.forms["Regresión y entorno"]
        self.boton(utilidades, "Ejecutar regresión", lambda: self.lanzar(
            "operacion_02/01_regresion_lineal.py", ("--sin-ventana",), "Regresión lineal"),
            principal=True).pack(side="left", padx=(0, 8))
        self.boton(utilidades, "Verificar entorno", lambda: self.lanzar(
            "verificar_entorno.py", ())).pack(side="left")
        self.mostrar_formulario("Styles")
        pie = tk.Frame(pagina, bg=FONDO)
        pie.pack(side="bottom", fill="x", pady=(9, 0))
        self.estado_tarea = self.etiqueta(pie, "Sin tareas en ejecución", wraplength=480)
        self.estado_tarea.pack(side="left", fill="x", expand=True)
        self.cancelar_tarea = self.boton(pie, "Detener tarea", self.detener_tarea)
        self.cancelar_tarea.pack(side="right")
        self.cancelar_tarea.cambiar(habilitado=False)
        caja, self.log = self.crear_texto(pagina)
        caja.pack(fill="both", expand=True)

    def mostrar_formulario(self, nombre):
        for clave, marco in self.forms.items():
            if clave == nombre:
                marco.pack(fill="x")
            else:
                marco.pack_forget()
            self.tabs[clave].cambiar(principal=clave == nombre)

    def crear_formulario_styles(self):
        marco = self.forms["Styles"]
        opciones_zip = tk.Frame(marco, bg=FONDO)
        opciones_zip.pack(fill="x", pady=(0, 6))
        self.zip = tk.StringVar()
        self.pesos = tk.StringVar()
        self.forzar = False
        self.boton(opciones_zip, "Elegir ZIP", lambda: self.elegir_archivo(self.zip, "*.zip")).pack(side="left", padx=(0, 8))
        self.boton(opciones_zip, "Preparar datos", self.preparar_datos).pack(side="left", padx=(0, 8))
        self.boton_forzar = self.boton(opciones_zip, "Forzar extracción", self.alternar_forzar)
        self.boton_forzar.pack(side="left", padx=(0, 8))
        self.etiqueta(opciones_zip, "", "pequena", textvariable=self.zip).pack(side="left", fill="x")
        campos = tk.Frame(marco, bg=FONDO)
        campos.pack(fill="x", pady=(4, 8))
        self.parametros = {}
        for etiqueta, bandera, valor in (
            ("Fase 1", "--epocas-fase1", "5"), ("Fase 2", "--epocas-fase2", "5"),
            ("Mín. por clase", "--min-muestras", "400"), ("Máx. por clase", "--max-muestras", "1500"),
        ):
            celda = tk.Frame(campos, bg=FONDO)
            celda.pack(side="left", padx=(0, 12))
            self.etiqueta(celda, etiqueta, "pequena").pack(fill="x")
            variable = tk.StringVar(value=valor)
            self.parametros[bandera] = variable
            tk.Entry(celda, textvariable=variable, width=9, relief="flat", highlightthickness=1,
                     highlightbackground=BORDE, highlightcolor=TEXTO, bg=CAMPO, fg=TEXTO,
                     insertbackground=TEXTO, selectbackground=ACTIVO, selectforeground=TEXTO).pack(fill="x", ipady=4)
        celda = tk.Frame(campos, bg=FONDO)
        celda.pack(side="left")
        self.tamano = tk.StringVar(value="Automático")
        self.etiqueta(celda, "Tamaño de entrada", "pequena").pack(fill="x")
        ttk.Combobox(celda, textvariable=self.tamano, values=("Automático", *TAMANOS),
                     state="readonly", width=12).pack()
        acciones = tk.Frame(marco, bg=FONDO)
        acciones.pack(fill="x")
        self.boton(acciones, "Entrenar Styles", lambda: self.entrenar_styles(False),
                   principal=True).pack(side="left", padx=(0, 8))
        self.boton(acciones, "Prueba rápida", lambda: self.entrenar_styles(True)).pack(side="left", padx=(0, 8))
        self.boton(acciones, "Pesos locales", lambda: self.elegir_archivo(self.pesos, "*.h5")).pack(side="left", padx=(0, 8))
        self.etiqueta(acciones, "", "pequena", textvariable=self.pesos).pack(side="left", fill="x")

    def elegir_archivo(self, variable, patron):
        titulo = "Elegir ZIP" if patron == "*.zip" else "Elegir pesos locales"
        ruta = self.elegir_ruta(titulo, (patron,))
        if ruta:
            variable.set(str(ruta))

    def elegir_ruta(self, titulo, patrones):
        ruta = seleccionar_archivo(self.raiz, self.fuentes, titulo, self.carpeta_archivos, patrones)
        if ruta:
            self.carpeta_archivos = ruta.parent
        return ruta

    def alternar_forzar(self):
        self.forzar = not self.forzar
        self.boton_forzar.cambiar(principal=self.forzar)

    def preparar_datos(self):
        argumentos = ["--zip", self.zip.get()] if self.zip.get() else []
        if self.forzar:
            argumentos.append("--forzar")
        self.lanzar("operacion_04/00_preparar_datos.py", argumentos, "Resolución del catálogo")

    def entrenar_styles(self, rapido):
        argumentos = ["--sin-ventana"]
        for bandera, variable in self.parametros.items():
            argumentos.extend((bandera, variable.get()))
        if self.tamano.get() != "Automático":
            argumentos.extend(("--tam-imagen", self.tamano.get()))
        if self.pesos.get():
            argumentos.extend(("--pesos-imagenet", self.pesos.get()))
        if rapido:
            argumentos.append("--rapido")
        self.lanzar("operacion_04/01_entrenar_styles.py", argumentos, "Curvas de Styles")

    def explorar(self):
        self.mostrar_vista("Entrenamiento")
        self.mostrar_formulario("Fashion MNIST")
        self.lanzar("operacion_01/01_explorar_dataset.py", ("--sin-ventana", "--guardar", self.muestra),
                    "Muestra de Fashion MNIST")

    def escribir(self, widget, texto, *, reemplazar=False):
        widget.configure(state="normal")
        if reemplazar:
            widget.delete("1.0", "end")
        widget.insert("end", texto)
        if widget == self.log:
            lineas = int(widget.index("end-1c").split(".")[0])
            if lineas > 700:
                widget.delete("1.0", f"{lineas - 700}.0")
            widget.see("end")
        else:
            widget.see("1.0")
        widget.configure(state="disabled")

    def lanzar(self, script, argumentos, resultado=None):
        if self.tarea is not None:
            self.estado_tarea.configure(text="Ya hay una tarea en ejecución.")
            return
        try:
            self.tarea = Tarea(script, argumentos)
        except OSError as error:
            self.estado_tarea.configure(text=str(error))
            return
        self.resultado_tarea = resultado
        self.escribir(self.log, f"{Path(script).name}\n", reemplazar=True)
        self.estado_tarea.configure(text="Tarea en ejecución")
        self.cancelar_tarea.cambiar(habilitado=True)

    def detener_tarea(self):
        tarea = self.tarea
        if tarea and confirmar(self.raiz, self.fuentes, "Detener tarea", "¿Detener la tarea en ejecución?", "Detener"):
            if self.tarea is not tarea:
                return
            tarea.detener()
            self.estado_tarea.configure(text="Deteniendo tarea…")

    def actualizar_tarea(self):
        if self.tarea is None:
            return
        lineas = []
        for evento in self.tarea.novedades():
            if isinstance(evento, str):
                lineas.append(evento)
            else:
                detenida = self.tarea.detenida
                resultado = self.resultado_tarea if evento == 0 and not detenida else None
                mensaje = "Tarea detenida" if detenida else ("Tarea completada" if evento == 0 else f"Error de ejecución ({evento})")
                self.estado_tarea.configure(text=mensaje)
                self.cancelar_tarea.cambiar(habilitado=False)
                self.tarea = self.resultado_tarea = None
                if resultado and self.vista == "Entrenamiento":
                    self.mostrar_vista("Resultados")
                    self.abrir_resultado(resultado)
                break
        if lineas:
            self.escribir(self.log, "\n".join(lineas) + "\n")

    def crear_resultados(self):
        pagina = self.pagina("Resultados", "Consulta las gráficas, métricas y reportes del proyecto.")
        cuerpo = tk.Frame(pagina, bg=FONDO)
        cuerpo.pack(fill="both", expand=True)
        lista = tk.Frame(cuerpo, bg=FONDO)
        lista.pack(side="left", fill="y", padx=(0, 14))
        self.botones_resultado = {}
        for nombre in ARCHIVOS:
            boton = self.boton(lista, nombre, lambda n=nombre: self.abrir_resultado(n), ancho=200)
            boton.pack(fill="x", pady=(0, 3))
            self.botones_resultado[nombre] = boton
        panel = tk.Frame(cuerpo, bg=FONDO)
        panel.pack(side="left", fill="both", expand=True)
        fila = tk.Frame(panel, bg=FONDO)
        fila.pack(fill="x", pady=(0, 8))
        self.titulo_resultado = self.etiqueta(fila, "Archivo", "seccion")
        self.titulo_resultado.pack(side="left")
        self.boton_muestra = self.boton(fila, "Generar muestra", self.explorar)
        self.visor_resultado = Visor(panel, self.fuentes, fondo=SUPERFICIE)
        self.visor_resultado.pack(fill="both", expand=True)
        self.caja_resultado, self.texto_resultado = self.crear_texto(panel)
        inicial = "Curvas de Styles" if (RESULTADOS / ARCHIVOS["Curvas de Styles"]).is_file() else "Curvas de Fashion MNIST"
        self.abrir_resultado(inicial)

    def abrir_resultado(self, nombre):
        ruta = self.muestra if ARCHIVOS[nombre] == self.muestra.name else RESULTADOS / ARCHIVOS[nombre]
        self.titulo_resultado.configure(text=nombre)
        for clave, boton in self.botones_resultado.items():
            boton.cambiar(principal=clave == nombre)
        self.boton_muestra.pack_forget()
        self.caja_resultado.pack_forget()
        self.visor_resultado.pack_forget()
        try:
            if ruta.suffix == ".png":
                with Image.open(ruta) as imagen:
                    vista = imagen.convert("RGB")
                if ruta != self.muestra:
                    vista = ImageOps.invert(vista)
                self.visor_resultado.mostrar(vista)
                self.visor_resultado.pack(fill="both", expand=True)
            else:
                texto = ruta.read_text(encoding="utf-8")
                if ruta.suffix == ".json":
                    texto = json.dumps(json.loads(texto), ensure_ascii=False, indent=2)
                self.caja_resultado.pack(fill="both", expand=True)
                self.escribir(self.texto_resultado, texto, reemplazar=True)
        except (OSError, ValueError):
            self.visor_resultado.mostrar(mensaje="El resultado todavía no está disponible")
            self.visor_resultado.pack(fill="both", expand=True)
            if ruta == self.muestra:
                self.boton_muestra.pack(side="right")

    def actualizar(self):
        self.recoger_inferencia()
        self.actualizar_camara()
        self.actualizar_tarea()
        if not self.cerrando:
            self.reloj = self.raiz.after(33, self.actualizar)

    def cerrar(self):
        if self.tarea and self.tarea.proceso.poll() is None:
            tarea = self.tarea
            if not confirmar(self.raiz, self.fuentes, "Salir", "¿Detener la tarea y cerrar el laboratorio?", "Salir"):
                return
            tarea.detener()
            try:
                tarea.proceso.wait(timeout=2)
            except TimeoutExpired:
                tarea.proceso.kill()
                tarea.proceso.wait()
        self.cerrando = True
        self.raiz.after_cancel(self.reloj)
        self.camara.apagar()
        if self.camara.activa():
            self.camara.hilo.join(timeout=0.5)
        self.ejecutor.shutdown(wait=False, cancel_futures=True)
        self.temporal.cleanup()
        self.raiz.destroy()
