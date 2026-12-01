import tkinter as tk
from fnmatch import fnmatch
from pathlib import Path
from tkinter import ttk

from .componentes import ACTIVO, BORDE, CAMPO, FONDO, SUPERFICIE, TEXTO, Boton, barra_oscura, oscurecer_titulo


def crear_modal(padre, titulo):
    ventana = tk.Toplevel(padre, bg=FONDO)
    ventana.withdraw()
    ventana.title(titulo)
    ventana.transient(padre)
    ventana.bind("<Escape>", lambda _: ventana.destroy())
    return ventana


def esperar_modal(ventana, padre, foco):
    ventana.update_idletasks()
    x = max(0, padre.winfo_rootx() + (padre.winfo_width() - ventana.winfo_reqwidth()) // 2)
    y = max(0, padre.winfo_rooty() + (padre.winfo_height() - ventana.winfo_reqheight()) // 2)
    ventana.geometry(f"+{x}+{y}")
    ventana.deiconify()
    oscurecer_titulo(ventana)
    if not ventana.winfo_viewable():
        ventana.wait_visibility()
    ventana.grab_set()
    foco.focus_set()
    padre.wait_window(ventana)


def confirmar(padre, fuentes, titulo, mensaje, accion):
    ventana = crear_modal(padre, titulo)
    ventana.resizable(False, False)
    cuerpo = tk.Frame(ventana, bg=FONDO, padx=24, pady=20)
    cuerpo.pack(fill="both", expand=True)
    tk.Label(cuerpo, text=mensaje, bg=FONDO, fg=TEXTO, font=fuentes["seccion"],
             wraplength=420, justify="left").pack(anchor="w")
    botones = tk.Frame(cuerpo, bg=FONDO)
    botones.pack(fill="x", pady=(18, 0))
    aceptado = False

    def aceptar():
        nonlocal aceptado
        aceptado = True
        ventana.destroy()

    Boton(botones, accion, aceptar, fuentes["normal"], principal=True).pack(side="right")
    cancelar = Boton(botones, "Cancelar", ventana.destroy, fuentes["normal"])
    cancelar.pack(side="right", padx=(0, 8))
    esperar_modal(ventana, padre, cancelar)
    return aceptado


def seleccionar_archivo(padre, fuentes, titulo, carpeta, patrones):
    ventana = crear_modal(padre, titulo)
    ventana.minsize(530, 400)
    cuerpo = tk.Frame(ventana, bg=FONDO, padx=20, pady=17)
    cuerpo.pack(fill="both", expand=True)
    ubicacion = tk.StringVar(ventana, value=str(carpeta))
    nombre = tk.StringVar(ventana)
    tipo = tk.StringVar(ventana, value="Archivos compatibles")
    salida = None
    rutas = []

    def entrada(marco, variable):
        return tk.Entry(marco, textvariable=variable, bg=CAMPO, fg=TEXTO, insertbackground=TEXTO,
                        selectbackground=ACTIVO, selectforeground=TEXTO, relief="flat", highlightthickness=1,
                        highlightbackground=BORDE, highlightcolor=TEXTO)

    def refrescar(nueva_carpeta):
        nonlocal carpeta, rutas
        try:
            candidatas = [(ruta, ruta.is_dir()) for ruta in nueva_carpeta.iterdir()]
        except OSError:
            estado.configure(text="No se pudo abrir esa carpeta.")
            return
        carpeta = nueva_carpeta
        ubicacion.set(str(carpeta))
        nombre.set("")
        estado.configure(text="")
        candidatas.sort(key=lambda elemento: (not elemento[1], elemento[0].name.casefold()))
        rutas = [(ruta, directorio) for ruta, directorio in candidatas
                 if directorio or tipo.get() == "Todos los archivos"
                 or any(fnmatch(ruta.name.casefold(), patron) for patron in patrones)]
        lista.delete(0, "end")
        lista.insert("end", *(f"{ruta.name}/" if directorio else ruta.name for ruta, directorio in rutas))

    def ir(_=None):
        try:
            refrescar(carpeta / Path(ubicacion.get().strip().strip('"')).expanduser())
        except (OSError, RuntimeError, ValueError):
            estado.configure(text="La ruta indicada no es válida.")

    def elegir(_=None):
        indices = lista.curselection()
        if indices:
            nombre.set(rutas[indices[0]][0].name)

    def abrir(_=None):
        nonlocal salida
        texto = nombre.get().strip().strip('"')
        if not texto:
            estado.configure(text="Selecciona un archivo o escribe su ruta.")
            return
        try:
            ruta = carpeta / Path(texto).expanduser()
            if ruta.is_dir():
                refrescar(ruta)
            elif ruta.is_file():
                salida = ruta
                ventana.destroy()
            else:
                estado.configure(text="No se encontró el archivo indicado.")
        except (OSError, RuntimeError, ValueError):
            estado.configure(text="La ruta indicada no es válida.")

    navegacion = tk.Frame(cuerpo, bg=FONDO)
    navegacion.pack(fill="x", pady=(0, 10))
    campo_ubicacion = entrada(navegacion, ubicacion)
    campo_ubicacion.pack(side="left", fill="x", expand=True, ipady=7)
    campo_ubicacion.bind("<Return>", ir)
    Boton(navegacion, "Ir", ir, fuentes["normal"]).pack(side="left", padx=(8, 0))
    Boton(navegacion, "Subir", lambda: refrescar(carpeta.parent), fuentes["normal"]).pack(side="left", padx=(8, 0))
    marco_lista = tk.Frame(cuerpo, bg=SUPERFICIE, highlightbackground=BORDE, highlightthickness=1)
    marco_lista.pack(fill="both", expand=True)
    lista = tk.Listbox(marco_lista, bg=SUPERFICIE, fg=TEXTO, selectforeground=TEXTO, selectbackground=ACTIVO,
                       highlightthickness=0, bd=0, exportselection=False, width=62, height=12)
    barra_oscura(marco_lista, lista)
    lista.pack(side="left", fill="both", expand=True)
    lista.bind("<<ListboxSelect>>", elegir)
    lista.bind("<Double-Button-1>", abrir)
    lista.bind("<Return>", abrir)
    pie = tk.Frame(cuerpo, bg=FONDO)
    pie.pack(fill="x", pady=(10, 0))
    tk.Label(pie, text="Nombre o ruta", bg=FONDO, fg=TEXTO).pack(side="left", padx=(0, 8))
    campo_nombre = entrada(pie, nombre)
    campo_nombre.pack(side="left", fill="x", expand=True, ipady=7)
    campo_nombre.bind("<Return>", abrir)
    filtro = ttk.Combobox(pie, textvariable=tipo, values=("Archivos compatibles", "Todos los archivos"),
                         state="readonly", width=21)
    filtro.pack(side="left", padx=(10, 0))
    filtro.bind("<<ComboboxSelected>>", lambda _: refrescar(carpeta))
    acciones = tk.Frame(cuerpo, bg=FONDO)
    acciones.pack(fill="x", pady=(12, 0))
    estado = tk.Label(acciones, bg=FONDO, fg=TEXTO, wraplength=295, justify="left")
    estado.pack(side="left")
    Boton(acciones, "Abrir", abrir, fuentes["normal"], principal=True).pack(side="right")
    Boton(acciones, "Cancelar", ventana.destroy, fuentes["normal"]).pack(side="right", padx=(0, 8))
    refrescar(carpeta)
    esperar_modal(ventana, padre, lista)
    return salida
