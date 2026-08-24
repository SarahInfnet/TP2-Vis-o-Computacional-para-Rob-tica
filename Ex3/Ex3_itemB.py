from __future__ import annotations

import cv2
import numpy as np


def redimensionar_exibicao(
    imagem,
    largura_maxima=1200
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


def main() -> None:
    # Utiliza as mesmas duas imagens do Item A.
    caminho_imagem1 = "Ex3/imagem1.jpeg"
    caminho_imagem2 = "Ex3/imagem2.jpeg"

    imagem1 = cv2.imread(caminho_imagem1)
    imagem2 = cv2.imread(caminho_imagem2)

    if imagem1 is None:
        raise FileNotFoundError(caminho_imagem1)

    if imagem2 is None:
        raise FileNotFoundError(caminho_imagem2)

    cinza1 = cv2.cvtColor(
        imagem1,
        cv2.COLOR_BGR2GRAY
    )

    cinza2 = cv2.cvtColor(
        imagem2,
        cv2.COLOR_BGR2GRAY
    )

    # Utiliza SIFT para extrair os keypoints e descritores
    # que serão usados no matching.
    detector = cv2.SIFT_create()

    keypoints1, descritores1 = detector.detectAndCompute(
        cinza1,
        None
    )

    keypoints2, descritores2 = detector.detectAndCompute(
        cinza2,
        None
    )

    if descritores1 is None or descritores2 is None:
        raise RuntimeError(
            "Não foi possível encontrar descritores."
        )

    # BFMatcher com cross-check.
    bf = cv2.BFMatcher(
        cv2.NORM_L2,
        crossCheck=True
    )

    matches_bf = bf.match(
        descritores1,
        descritores2
    )

    matches_bf = sorted(
        matches_bf,
        key=lambda match: match.distance
    )

    # FLANN para matching aproximado.
    indice_flann = dict(
        algorithm=1,
        trees=5
    )

    busca_flann = dict(
        checks=50
    )

    flann = cv2.FlannBasedMatcher(
        indice_flann,
        busca_flann
    )

    matches_flann = flann.knnMatch(
        descritores1,
        descritores2,
        k=2
    )

    bons_matches = []

    # Teste da razão de Lowe com threshold 0.75.
    for primeiro, segundo in matches_flann:
        if primeiro.distance < 0.75 * segundo.distance:
            bons_matches.append(primeiro)

    print(
        f"Matches BFMatcher: {len(matches_bf)}"
    )

    print(
        f"Matches após teste de Lowe: "
        f"{len(bons_matches)}"
    )

    visualizacao_bf = cv2.drawMatches(
        imagem1,
        keypoints1,
        imagem2,
        keypoints2,
        matches_bf[:50],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    visualizacao_flann = cv2.drawMatches(
        imagem1,
        keypoints1,
        imagem2,
        keypoints2,
        bons_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    # Redimensiona somente para exibição.
    visualizacao_bf = redimensionar_exibicao(
        visualizacao_bf,
        largura_maxima=1200
    )

    visualizacao_flann = redimensionar_exibicao(
        visualizacao_flann,
        largura_maxima=1200
    )

    cv2.imshow(
        "Matches - BFMatcher",
        visualizacao_bf
    )

    cv2.imshow(
        "Matches - FLANN + Lowe",
        visualizacao_flann
    )

    if len(bons_matches) < 4:
        raise RuntimeError(
            "São necessários pelo menos 4 matches "
            "para calcular a homografia."
        )

    pontos1 = np.float32(
        [
            keypoints1[match.queryIdx].pt
            for match in bons_matches
        ]
    ).reshape(-1, 1, 2)

    pontos2 = np.float32(
        [
            keypoints2[match.trainIdx].pt
            for match in bons_matches
        ]
    ).reshape(-1, 1, 2)

    # Calcula a homografia utilizando RANSAC.
    homografia, mascara = cv2.findHomography(
        pontos1,
        pontos2,
        cv2.RANSAC,
        5.0
    )

    if homografia is None:
        raise RuntimeError(
            "Não foi possível calcular a homografia."
        )

    inliers = int(mascara.sum())

    print(
        f"Inliers encontrados pelo RANSAC: {inliers}"
    )

    # Alinha a imagem 1 com a imagem 2.
    alinhada = cv2.warpPerspective(
        imagem1,
        homografia,
        (imagem2.shape[1], imagem2.shape[0])
    )

    # Redimensiona apenas para mostrar na tela.
    alinhada_exibicao = redimensionar_exibicao(
        alinhada,
        largura_maxima=800
    )

    cv2.imshow(
        "Imagem 1 alinhada a Imagem 2",
        alinhada_exibicao
    )

    # Os inliers representam correspondências geometricamente
    # consistentes entre as duas imagens. Em robótica, isso é
    # importante para localização visual, pois ajuda o sistema
    # a relacionar diferentes observações da mesma cena e reduz
    # a influência de correspondências incorretas.

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()