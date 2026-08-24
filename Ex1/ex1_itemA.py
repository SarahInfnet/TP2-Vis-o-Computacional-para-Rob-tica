from __future__ import annotations

import argparse

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--esquerda",
        default="dados/gerados/estereo_esquerda.png"
    )
    parser.add_argument(
        "--direita",
        default="dados/gerados/estereo_direita.png"
    )
    parser.add_argument("--num-disparidades", type=int, default=96)
    parser.add_argument("--bloco", type=int, default=5)
    args = parser.parse_args()

    if args.num_disparidades <= 0 or args.num_disparidades % 16 != 0:
        raise ValueError(
            "--num-disparidades deve ser positivo e múltiplo de 16."
        )

    if args.bloco < 3 or args.bloco % 2 == 0:
        raise ValueError(
            "--bloco deve ser ímpar e pelo menos 3."
        )

    esquerda = cv2.imread(args.esquerda, cv2.IMREAD_GRAYSCALE)
    direita = cv2.imread(args.direita, cv2.IMREAD_GRAYSCALE)

    if esquerda is None or direita is None:
        raise FileNotFoundError(
            "Informe um par estéreo válido."
        )

    if esquerda.shape != direita.shape:
        raise ValueError(
            "As imagens esquerda e direita precisam ter a mesma forma."
        )

    canais = 1

    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=args.num_disparidades,
        blockSize=args.bloco,
        P1=8 * canais * args.bloco**2,
        P2=32 * canais * args.bloco**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32
    )

    disparidade = sgbm.compute(
        esquerda,
        direita
    ).astype(np.float32) / 16.0

    normalizada = cv2.normalize(
        disparidade,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
        dtype=cv2.CV_8U
    )

    mapa_colorido = cv2.applyColorMap(
        normalizada,
        cv2.COLORMAP_JET
    )

    # Maior disparidade indica menor profundidade relativa,
    # ou seja, um objeto mais próximo da câmera.
    y_proximo, x_proximo = np.unravel_index(
        np.argmax(normalizada),
        normalizada.shape
    )

    # Menor disparidade indica maior profundidade relativa,
    # ou seja, um objeto mais distante.
    y_distante, x_distante = np.unravel_index(
        np.argmin(normalizada),
        normalizada.shape
    )

    print(
        f"Pixel mais próximo: ({x_proximo}, {y_proximo}) "
        f"valor normalizado={normalizada[y_proximo, x_proximo]}"
    )

    print(
        f"Pixel mais distante: ({x_distante}, {y_distante}) "
        f"valor normalizado={normalizada[y_distante, x_distante]}"
    )

    cv2.imshow("Esquerda", esquerda)
    cv2.imshow("Direita", direita)
    cv2.imshow("Mapa de disparidade", mapa_colorido)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()