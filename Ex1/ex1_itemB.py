from __future__ import annotations

import argparse

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--largura", type=int, default=640)
    args = parser.parse_args()

    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        raise RuntimeError(
            "Câmera indisponível ou sem permissão."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.largura)

    try:
        while True:
            ok, quadro = camera.read()

            if not ok:
                break

            # 1. Segmentação do objeto por faixa de cor HSV.
            hsv = cv2.cvtColor(
                quadro,
                cv2.COLOR_BGR2HSV
            )

            limite_inferior = np.array(
                [85, 60, 30],
                dtype=np.uint8
            )

            limite_superior = np.array(
                [140, 255, 255],
                dtype=np.uint8
            )

            mascara = cv2.inRange(
                hsv,
                limite_inferior,
                limite_superior
            )

            # 2. Limpeza da máscara usando erosão e dilatação.
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (7, 7)
            )

            mascara = cv2.erode(
                mascara,
                kernel,
                iterations=1
            )

            mascara = cv2.dilate(
                mascara,
                kernel,
                iterations=2
            )

            contornos, _ = cv2.findContours(
                mascara,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            resultado = quadro.copy()

            # Área total do frame.
            area_frame = quadro.shape[0] * quadro.shape[1]

            if contornos:
                # Seleciona o maior objeto encontrado.
                maior = max(
                    contornos,
                    key=cv2.contourArea
                )

                area_roi = cv2.contourArea(maior)

                # Extrai a região de interesse.
                x, y, largura, altura = cv2.boundingRect(
                    maior
                )

                roi = quadro[
                    y:y + altura,
                    x:x + largura
                ]

                # 3. Cria uma camada colorida sobre o objeto segmentado.
                camada = resultado.copy()
                camada[mascara > 0] = (0, 255, 0)

                # Aplica transparência sobre a máscara colorida.
                resultado = cv2.addWeighted(
                    camada,
                    0.4,
                    resultado,
                    0.6,
                    0
                )

                # Destaca a ROI com um retângulo.
                cv2.rectangle(
                    resultado,
                    (x, y),
                    (x + largura, y + altura),
                    (0, 0, 0),
                    3
                )

                # 4. Calcula a proporção da área da ROI
                # em relação à área total do frame.
                proporcao = (
                    100.0 * area_roi / area_frame
                )

            else:
                proporcao = 0.0

            # Imprime a proporção em todos os frames.
            print(
                f"Área da ROI: {proporcao:.2f}%"
            )

            cv2.imshow(
                "Segmentação de ROI — q: sair",
                resultado
            )

            tecla = cv2.waitKey(1) & 0xFF

            if tecla == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()