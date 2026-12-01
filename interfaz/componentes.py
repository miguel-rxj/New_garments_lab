import sys
import tkinter as tk
from pathlib import Path
from tkinter import font, ttk

from PIL import Image, ImageDraw, ImageTk


FONDO = "#101010"
SUPERFICIE = "#181818"
CAMPO = "#202020"
ACTIVO = "#383838"
BORDE = "#414141"
CONTORNO = "#777777"
TEXTO = "#ffffff"


def registrar_geist():
    if sys.platform == "win32":
        from ctypes import WinDLL, c_uint, c_void_p, c_wchar_p

        carpeta = Path(__file__).with_name("fuentes")
        registrar = WinDLL("gdi32").AddFontResourceExW
        registrar.argtypes = (c_wchar_p, c_uint, c_void_p)
        for ruta in carpeta.glob("*.ttf"):
            registrar(str(ruta), 0x10, None)


def oscurecer_titulo(ventana):
    if sys.platform != "win32":
        return
    from ctypes import WinDLL, byref, c_uint, c_void_p, sizeof

    ventana.update_idletasks()
    metodo = WinDLL("dwmapi").DwmSetWindowAttribute
    metodo.argtypes = (c_void_p, c_uint, c_void_p, c_uint)
    marco = int(ventana.wm_frame(), 0)
    # Atributos DWM para modo oscuro, color de la barra y color del título.
    for atributo, valor in ((20, 1), (35, 0x181818), (36, 0xFFFFFF)):
        dato = c_uint(valor)
        metodo(marco, atributo, byref(dato), sizeof(dato))


def configurar_estilo(raiz):
    familias = set(font.families(raiz))
    familia = "Geist" if "Geist" in familias else ("Segoe UI" if "Segoe UI" in familias else "TkDefaultFont")
    titulos = "Geist SemiBold" if familia == "Geist" and "Geist SemiBold" in familias else familia
    fuentes = {
        "normal": (familia, 10),
        "pequena": (familia, 9),
        "seccion": (titulos, 12, "bold" if titulos == familia else "normal"),
        "titulo": (titulos, 34, "bold" if titulos == familia else "normal"),
        "marca": (titulos, 16, "bold" if titulos == familia else "normal"),
        "numero": (titulos, 15, "bold" if titulos == familia else "normal"),
        "codigo": ("Consolas", 9),
    }
    raiz.option_add("*Font", fuentes["normal"])
    for opcion, valor in (("background", CAMPO), ("foreground", TEXTO), ("selectBackground", ACTIVO),
                         ("selectForeground", TEXTO), ("highlightThickness", 0)):
        raiz.option_add(f"*TCombobox*Listbox.{opcion}", valor)
    estilo = ttk.Style(raiz)
    estilo.theme_use("clam")
    estilo.configure("TCombobox", foreground=TEXTO, background=CAMPO, fieldbackground=CAMPO,
                     bordercolor=BORDE, lightcolor=CAMPO, darkcolor=CAMPO, arrowcolor=TEXTO,
                     insertcolor=TEXTO, selectbackground=ACTIVO, selectforeground=TEXTO, arrowsize=14, padding=5)
    estilo.map("TCombobox", fieldbackground=[("readonly", CAMPO)],
               bordercolor=[("focus", CONTORNO)], background=[("active", ACTIVO), ("pressed", ACTIVO)],
               lightcolor=[("focus", CAMPO)], darkcolor=[("focus", CAMPO)])
    estilo.configure("Vertical.TScrollbar", troughcolor=SUPERFICIE, background=ACTIVO,
                     bordercolor=SUPERFICIE, lightcolor=ACTIVO, darkcolor=ACTIVO, arrowcolor=TEXTO)
    estilo.map("Vertical.TScrollbar", background=[("active", BORDE), ("pressed", BORDE)])
    return fuentes


def barra_oscura(padre, contenido):
    barra = ttk.Scrollbar(padre, orient="vertical", command=contenido.yview)
    contenido.configure(yscrollcommand=barra.set)
    barra.pack(side="right", fill="y")


class Boton(tk.Canvas):
    """Botón de contorno continuo, con foco y activación por teclado."""

    def __init__(self, padre, texto, accion, fuente, *, ancho=None, principal=False, fondo=FONDO, radio=20):
        self.fuente = font.Font(root=padre, font=fuente)
        self.accion, self.texto = accion, texto
        self.principal, self.habilitado, self.encima = principal, True, False
        self.fondo, self.radio = fondo, radio
        self.forma = self.tk_forma = None
        super().__init__(padre, width=ancho or self.fuente.measure(texto) + 32, height=42,
                         highlightthickness=0, bd=0, bg=fondo, takefocus=1, cursor="hand2")
        self.bind("<Configure>", self.dibujar)
        self.bind("<Enter>", lambda evento: self.marcar(True))
        self.bind("<Leave>", lambda evento: self.marcar(False))
        self.bind("<FocusIn>", self.dibujar)
        self.bind("<FocusOut>", self.dibujar)
        self.bind("<Button-1>", lambda evento: self.focus_set() if self.habilitado else None)
        self.bind("<ButtonRelease-1>", self.activar)
        self.bind("<Return>", self.activar)
        self.bind("<space>", self.activar)

    def marcar(self, encima):
        self.encima = encima
        self.dibujar()

    def cambiar(self, *, texto=None, principal=None, habilitado=None):
        if texto is not None:
            self.texto = texto
        if principal is not None:
            self.principal = principal
        if habilitado is not None:
            self.habilitado = habilitado
            self.configure(takefocus=int(habilitado), cursor="hand2" if habilitado else "arrow")
        self.dibujar()

    def activar(self, evento=None):
        dentro = evento is None or evento.type != tk.EventType.ButtonRelease or (
            0 <= evento.x < self.winfo_width() and 0 <= evento.y < self.winfo_height()
        )
        if self.habilitado and dentro:
            self.accion()
        return "break"

    def dibujar(self, evento=None):
        self.delete("all")
        ancho, alto = self.winfo_width(), self.winfo_height()
        if min(ancho, alto) < 6:
            return
        color = CAMPO if self.encima else SUPERFICIE
        contorno = CONTORNO
        if not self.habilitado:
            color, contorno = self.fondo, BORDE
        elif self.principal:
            color, contorno = ACTIVO, TEXTO
        forma = ancho, alto, color, contorno
        if forma != self.forma:
            escala = 4
            lienzo = Image.new("RGB", (ancho * escala, alto * escala), self.fondo)
            radio = min(self.radio, (alto - 2) / 2, (ancho - 2) / 2)
            ImageDraw.Draw(lienzo).rounded_rectangle(
                (0, 0, lienzo.width - 1, lienzo.height - 1), radius=radio * escala,
                fill=color, outline=contorno, width=escala,
            )
            self.tk_forma = ImageTk.PhotoImage(lienzo.resize((ancho, alto), Image.Resampling.LANCZOS), master=self)
            self.forma = forma
        self.create_image(0, 0, anchor="nw", image=self.tk_forma)
        if self.focus_get() == self and self.habilitado:
            self.create_line(ancho / 2 - 13, alto - 7, ancho / 2 + 13, alto - 7, fill=TEXTO)
        self.create_text(ancho / 2, alto / 2, text=self.texto, font=self.fuente, fill=TEXTO)


class Visor(tk.Canvas):
    def __init__(self, padre, fuentes, *, alto=300, fondo="#080808"):
        super().__init__(padre, bg=fondo, width=1, height=alto, bd=0, highlightthickness=0)
        self.fuentes = fuentes
        self.imagen = self.tk_imagen = self.recuadro = None
        self.mensaje = ""
        self.bind("<Configure>", self.dibujar)

    def mostrar(self, imagen=None, mensaje="", recuadro=None):
        self.imagen, self.mensaje, self.recuadro = imagen, mensaje, recuadro
        self.dibujar()

    def dibujar(self, evento=None):
        self.delete("all")
        ancho, alto = self.winfo_width(), self.winfo_height()
        centro = ancho // 2, alto // 2
        if self.imagen is None:
            self.tk_imagen = None
            self.create_text(*centro, text=self.mensaje, fill=TEXTO,
                             font=self.fuentes["normal"], width=max(1, ancho - 30), justify="center")
            return
        factor = min(max(1, ancho) / self.imagen.width, max(1, alto) / self.imagen.height)
        medida = max(1, round(self.imagen.width * factor)), max(1, round(self.imagen.height * factor))
        metodo = Image.Resampling.NEAREST if max(self.imagen.size) <= 28 else Image.Resampling.BILINEAR
        self.tk_imagen = ImageTk.PhotoImage(self.imagen.resize(medida, metodo), master=self)
        self.create_image(*centro, image=self.tk_imagen)
        if self.recuadro:
            x, y, lado = self.recuadro
            x = (ancho - medida[0]) / 2 + x * factor
            y = (alto - medida[1]) / 2 + y * factor
            lado *= factor
            for color, grosor in ((FONDO, 4), (TEXTO, 2)):
                self.create_rectangle(x, y, x + lado, y + lado, outline=color, width=grosor)
