import tkinter as tk

from interfaz.aplicacion import Aplicacion
from interfaz.componentes import oscurecer_titulo, registrar_geist


def main():
    registrar_geist()
    raiz = tk.Tk()
    Aplicacion(raiz)
    oscurecer_titulo(raiz)
    raiz.mainloop()


if __name__ == "__main__":
    main()
