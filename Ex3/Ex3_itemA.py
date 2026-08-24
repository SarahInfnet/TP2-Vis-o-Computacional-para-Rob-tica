from __future__ import annotations

import time

import cv2


def redimensionar_exibicao(
    imagem,
    largura_maxima=600
):
    altura, largura = imagem.shape[:2]

    if largura > largura_maxima:
        proporcao = largura_maxima / largura
        nova_altura = int(altura * proporcao)

        imagem = cv2.resize(
            imagem,
            (largura_maxima, nova_altura)
        )

    return imagem


def mesma_altura(imagem1, imagem2):
    altura1, largura1 = imagem1.shape[:2]
    altura2, largura2 = imagem2.shape[:2]

    if altura1 > altura2:
        proporcao = altura2 / altura1
        nova_largura = int(largura1 * proporcao)

        imagem1 = cv2.resize(
            imagem1,
            (nova_largura, altura2)
        )

    elif altura2 > altura1:
        proporcao = altura1 / altura2
        nova_largura = int(largura2 * proporcao)

        imagem2 = cv2.resize(
            imagem2,
            (nova_largura, altura1)
        )

    return imagem1, imagem2


def processar(imagem, metodos):
    cinza = cv2.cvtColor(
        imagem,
        cv2.COLOR_BGR2GRAY
    )

    resultados = {}
    visualizacoes = {}

    for nome, detector in metodos.items():
        inicio = time.perf_counter()

        keypoints, descritores = detector.detectAndCompute(
            cinza,
            None
        )

        fim = time.perf_counter()

        tempo_ms = (fim - inicio) * 1000

        dimensao = (
            descritores.shape[1]
            if descritores is not None
            else 0
        )

        resultados[nome] = (
            len(keypoints),
            tempo_ms,
            dimensao
        )

        visualizacao = cv2.drawKeypoints(
            imagem,
            keypoints,
            None
        )

        visualizacoes[nome] = visualizacao

    return resultados, visualizacoes


def main() -> None:
    caminho_imagem1 = "Ex3/imagem1.jpeg"
    caminho_imagem2 = "Ex3/imagem2.jpeg"

    imagem1 = cv2.imread(caminho_imagem1)
    imagem2 = cv2.imread(caminho_imagem2)

    if imagem1 is None:
        raise FileNotFoundError(caminho_imagem1)

    if imagem2 is None:
        raise FileNotFoundError(caminho_imagem2)

    metodos = {
        "SIFT": cv2.SIFT_create(),
        "ORB": cv2.ORB_create(),
        "AKAZE": cv2.AKAZE_create(),
    }

    resultado1, visualizacoes1 = processar(
        imagem1,
        metodos
    )

    resultado2, visualizacoes2 = processar(
        imagem2,
        metodos
    )

    # Exibe as duas imagens juntas para cada método.
    for nome in metodos:
        visualizacao1 = redimensionar_exibicao(
            visualizacoes1[nome],
            largura_maxima=600
        )

        visualizacao2 = redimensionar_exibicao(
            visualizacoes2[nome],
            largura_maxima=600
        )

        visualizacao1, visualizacao2 = mesma_altura(
            visualizacao1,
            visualizacao2
        )

        imagens_juntas = cv2.hconcat(
            [visualizacao1, visualizacao2]
        )

        cv2.imshow(
            f"{nome} - Imagem 1 e Imagem 2",
            imagens_juntas
        )

    print("\nTABELA COMPARATIVA - IMAGEM 1")
    print("-" * 60)

    print(
        f"{'Metodo':<10}"
        f"{'Keypoints':<15}"
        f"{'Tempo (ms)':<15}"
        f"{'Dimensao':<10}"
    )

    print("-" * 60)

    for nome in metodos:
        quantidade, tempo_ms, dimensao = resultado1[nome]

        print(
            f"{nome:<10}"
            f"{quantidade:<15}"
            f"{tempo_ms:<15.2f}"
            f"{dimensao:<10}"
        )

    print("\nTABELA COMPARATIVA - IMAGEM 2")
    print("-" * 60)

    print(
        f"{'Metodo':<10}"
        f"{'Keypoints':<15}"
        f"{'Tempo (ms)':<15}"
        f"{'Dimensao':<10}"
    )

    print("-" * 60)

    for nome in metodos:
        quantidade, tempo_ms, dimensao = resultado2[nome]

        print(
            f"{nome:<10}"
            f"{quantidade:<15}"
            f"{tempo_ms:<15.2f}"
            f"{dimensao:<10}"
        )

    # Tabela comparativa:
    #
    # SIFT tende a ser mais robusto para variações de escala e rotação,
    # porém possui maior custo computacional.
    #
    # ORB costuma ser mais rápido e utiliza descritores binários, sendo
    # interessante para aplicações em tempo real e sistemas embarcados.
    #
    # AKAZE busca um equilíbrio entre robustez e desempenho, podendo ser
    # uma alternativa para aplicações de visão computacional em robótica.

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()