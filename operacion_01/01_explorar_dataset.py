import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from keras.datasets import fashion_mnist


CATEGORIAS = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)


def main():
    parser = argparse.ArgumentParser(description="Explora las primeras 20 imágenes de Fashion MNIST.")
    parser.add_argument("--sin-ventana", action="store_true", help="Omite la ventana de Matplotlib.")
    parser.add_argument("--guardar", type=Path, help="Guarda la cuadrícula en la ruta indicada.")
    argumentos = parser.parse_args()

    (imagenes_entrenamiento, etiquetas_entrenamiento), (imagenes_prueba, etiquetas_prueba) = (
        fashion_mnist.load_data()
    )
    print("Imágenes de entrenamiento:", imagenes_entrenamiento.shape)
    print("Etiquetas de entrenamiento:", etiquetas_entrenamiento.shape)
    print("Imágenes de prueba:", imagenes_prueba.shape)
    print("Etiquetas de prueba:", etiquetas_prueba.shape)

    figura, ejes = plt.subplots(4, 5, figsize=(14, 8), layout="constrained")
    for eje, imagen, etiqueta in zip(ejes.flat, imagenes_entrenamiento[:20], etiquetas_entrenamiento[:20]):
        eje.imshow(imagen, cmap="binary")
        eje.set_title(CATEGORIAS[etiqueta])
        eje.axis("off")

    if argumentos.guardar:
        figura.savefig(argumentos.guardar, dpi=130)
    if not argumentos.sin_ventana:
        plt.show()
    plt.close(figura)


if __name__ == "__main__":
    main()
