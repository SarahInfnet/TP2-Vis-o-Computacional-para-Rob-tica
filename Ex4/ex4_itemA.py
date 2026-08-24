from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import matplotlib.pyplot as plt


def main() -> None:
    # Carrega o dataset Fashion-MNIST.
    (imagens_treino, classes_treino), (
        imagens_teste,
        classes_teste
    ) = keras.datasets.fashion_mnist.load_data()

    # Normaliza os valores dos pixels para o intervalo entre 0 e 1.
    imagens_treino = imagens_treino.astype("float32") / 255.0
    imagens_teste = imagens_teste.astype("float32") / 255.0

    # Adiciona o canal das imagens: 28x28 -> 28x28x1.
    imagens_treino = imagens_treino[..., None]
    imagens_teste = imagens_teste[..., None]

    modelo = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),

            layers.Conv2D(
                32,
                (3, 3),
                activation="relu"
            ),
            layers.MaxPooling2D(
                (2, 2)
            ),

            layers.Conv2D(
                64,
                (3, 3),
                activation="relu"
            ),
            layers.MaxPooling2D(
                (2, 2)
            ),

            layers.Flatten(),

            layers.Dense(
                128,
                activation="relu",
                name="features"
            ),

            layers.Dense(
                10,
                activation="softmax"
            )
        ]
    )

    modelo.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    historico = modelo.fit(
        imagens_treino,
        classes_treino,
        validation_split=0.2,
        epochs=10,
        batch_size=64
    )

    # Salva o modelo para utilização no Item B.
    modelo.save("modelo_cnn.keras")

    # Avaliação no conjunto de teste.
    loss, acuracia = modelo.evaluate(
        imagens_teste,
        classes_teste,
        verbose=0
    )

    print(
        f"\nAcurácia final no conjunto de teste: "
        f"{acuracia * 100:.2f}%"
    )

    # Gráfico da acurácia.
    plt.figure()

    plt.plot(
        historico.history["accuracy"],
        label="Treino"
    )

    plt.plot(
        historico.history["val_accuracy"],
        label="Validação"
    )

    plt.title("Acurácia durante o treinamento")
    plt.xlabel("Época")
    plt.ylabel("Acurácia")
    plt.legend()

    # Gráfico da loss.
    plt.figure()

    plt.plot(
        historico.history["loss"],
        label="Treino"
    )

    plt.plot(
        historico.history["val_loss"],
        label="Validação"
    )

    plt.title("Loss durante o treinamento")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()


    acuracia_treino = historico.history["accuracy"]
    acuracia_validacao = historico.history["val_accuracy"]

    loss_treino = historico.history["loss"]
    loss_validacao = historico.history["val_loss"]

    if (
        acuracia_treino[-1] > acuracia_validacao[-1]
        and loss_validacao[-1] > loss_validacao[-2]
    ):
        print(
            "\nHá indício de overfitting: "
            "a acurácia de treino continua superior à validação "
            "e a loss de validação aumentou no final."
        )
    else:
        print(
            "\nNão há indício forte de overfitting nas últimas épocas."
        )


    plt.show()


if __name__ == "__main__":
    main()