from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np

from sklearn.decomposition import PCA
from tensorflow import keras


def main() -> None:
    # Carrega o dataset Fashion-MNIST.
    (_, _), (
        imagens_teste,
        classes_teste
    ) = keras.datasets.fashion_mnist.load_data()

    # Normaliza os valores dos pixels para o intervalo entre 0 e 1.
    imagens_teste = imagens_teste.astype("float32") / 255.0

    # Adiciona o canal das imagens: 28x28 -> 28x28x1.
    imagens_teste_cnn = imagens_teste[..., None]

    # ------------------------------------------------
    # SELEÇÃO DAS 20 IMAGENS
    # ------------------------------------------------

    # Seleciona 4 imagens de cada uma das 5 primeiras classes.
    indices = []

    for classe in range(5):
        encontrados = np.where(
            classes_teste == classe
        )[0][:4]

        indices.extend(encontrados)

    indices = np.array(indices)

    imagens = imagens_teste_cnn[indices]
    classes = classes_teste[indices]

    print(
        f"Quantidade de imagens utilizadas: "
        f"{len(imagens)}"
    )

    # ------------------------------------------------
    # CNN COMO EXTRATOR DE FEATURES
    # ------------------------------------------------

    # Carrega a CNN treinada no Item A.
    modelo = keras.models.load_model(
        "modelo_cnn.keras"
    )

    # Cria um novo modelo que utiliza como saída
    # a camada Dense de 128 neurônios chamada "features".
    #
    # Foi utilizado modelo.inputs em vez de modelo.input
    # para compatibilidade com versões recentes do Keras.
    extrator = keras.Model(
        inputs=modelo.inputs,
        outputs=modelo.get_layer("features").output
    )

    # Extrai as features das 20 imagens.
    features_cnn = extrator.predict(
        imagens,
        verbose=0
    )

    print(
        f"Dimensão das features da CNN: "
        f"{features_cnn.shape}"
    )

    # ------------------------------------------------
    # PCA DAS FEATURES DA CNN
    # ------------------------------------------------

    # Reduz os 128 valores das features para 2 dimensões.
    pca_cnn = PCA(
        n_components=2
    )

    features_cnn_2d = pca_cnn.fit_transform(
        features_cnn
    )

    plt.figure()

    for classe in np.unique(classes):
        mascara = classes == classe

        plt.scatter(
            features_cnn_2d[mascara, 0],
            features_cnn_2d[mascara, 1],
            label=f"Classe {classe}"
        )

    plt.title(
        "PCA das features extraídas pela CNN"
    )

    plt.xlabel("Componente principal 1")
    plt.ylabel("Componente principal 2")
    plt.legend()

    # ------------------------------------------------
    # DESCRITORES ORB
    # ------------------------------------------------

    # Cria o detector ORB.
    orb = cv2.ORB_create()

    features_orb = []

    for imagem in imagens_teste[indices]:

        # Converte novamente para 8 bits,
        # necessário para utilização do ORB.
        imagem_uint8 = (
            imagem * 255
        ).astype(np.uint8)

        keypoints, descritores = (
            orb.detectAndCompute(
                imagem_uint8,
                None
            )
        )

        if descritores is None:
            # Caso nenhum ponto de interesse seja encontrado.
            vetor = np.zeros(
                32,
                dtype=np.float32
            )

        else:
            # O ORB pode produzir vários descritores
            # para uma única imagem.
            #
            # A média transforma todos eles em um
            # único vetor representativo da imagem.
            vetor = descritores.mean(
                axis=0
            ).astype(np.float32)

        features_orb.append(
            vetor
        )

    features_orb = np.array(
        features_orb
    )

    print(
        f"Dimensão das features ORB: "
        f"{features_orb.shape}"
    )

    # ------------------------------------------------
    # PCA DOS DESCRITORES ORB
    # ------------------------------------------------

    # Reduz as features ORB para duas dimensões.
    pca_orb = PCA(
        n_components=2
    )

    features_orb_2d = pca_orb.fit_transform(
        features_orb
    )

    plt.figure()

    for classe in np.unique(classes):
        mascara = classes == classe

        plt.scatter(
            features_orb_2d[mascara, 0],
            features_orb_2d[mascara, 1],
            label=f"Classe {classe}"
        )

    plt.title(
        "PCA dos descritores ORB"
    )

    plt.xlabel("Componente principal 1")
    plt.ylabel("Componente principal 2")
    plt.legend()

    # ------------------------------------------------
    # ANÁLISE
    # ------------------------------------------------

    print("\nAnálise:")

    print(
        "A CNN aprende features durante o treinamento "
        "com o objetivo de diferenciar as classes."
    )

    print(
        "Se as imagens de uma mesma classe aparecem próximas "
        "e as diferentes classes aparecem separadas no gráfico "
        "da PCA, isso indica uma representação mais discriminativa."
    )

    print(
        "O ORB utiliza características locais baseadas em "
        "pontos de interesse e não aprende diretamente "
        "as classes do dataset."
    )

    print(
        "Assim, espera-se que as features aprendidas pela CNN "
        "apresentem maior separabilidade entre as classes "
        "do que os descritores ORB."
    )

    print(
        "A comparação deve ser feita visualmente observando "
        "a organização dos grupos nos dois gráficos de PCA."
    )

    # Exibe os dois gráficos.
    plt.show()


if __name__ == "__main__":
    main()