from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--largura", type=int, default=640)
    args = parser.parse_args()

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        raise RuntimeError("Câmera indisponível ou sem permissão.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.largura)

    pasta = Path("dados/faces_detectadas")
    pasta.mkdir(parents=True, exist_ok=True)

    configuracoes = [
        (1.1, 5),
        (1.3, 8),
    ]

    contador = 0

    try:
        for indice, (escala, vizinhos) in enumerate(
            configuracoes,
            start=1
        ):
            print()
            print(f"Configuração {indice}")
            print(f"scaleFactor={escala}")
            print(f"minNeighbors={vizinhos}")
            print("Pressione 'q' para testar a próxima configuração.")

            total_frames = 0
            frames_com_deteccao = 0

            while True:
                ok, quadro = camera.read()

                if not ok:
                    break

                total_frames += 1

                cinza = cv2.cvtColor(
                    quadro,
                    cv2.COLOR_BGR2GRAY
                )

                entrada = cv2.equalizeHist(cinza)

                faces = detector.detectMultiScale(
                    entrada,
                    scaleFactor=escala,
                    minNeighbors=vizinhos,
                    minSize=(50, 50)
                )

                if len(faces) > 0:
                    frames_com_deteccao += 1

                # Desenha um bounding box em cada rosto detectado.
                for x, y, w, h in faces:
                    cv2.rectangle(
                        quadro,
                        (x, y),
                        (x + w, y + h),
                        (40, 210, 40),
                        2
                    )

                # Para salvar, utiliza a maior face detectada,
                # seguindo a lógica do exemplo de coleta do professor.
                maior = (
                    max(faces, key=lambda f: f[2] * f[3])
                    if len(faces)
                    else None
                )

                if maior is not None:
                    x, y, w, h = maior

                    # Extrai a ROI facial.
                    face = cinza[y:y + h, x:x + w]

                    # Redimensiona para 48x48 pixels.
                    face = cv2.resize(
                        face,
                        (48, 48),
                        interpolation=cv2.INTER_AREA
                    )

                    # Salva a imagem numerada.
                    caminho = pasta / f"face_{contador:03d}.png"

                    cv2.imwrite(
                        str(caminho),
                        face
                    )

                    contador += 1

                # Trade-off entre sensibilidade e especificidade:
                #
                # Configuração 1: scaleFactor=1.1 e minNeighbors=5.
                # Valores menores tornam o detector mais sensível,
                # aumentando a chance de detectar rostos, mas também
                # podem aumentar os falsos positivos.
                #
                # Configuração 2: scaleFactor=1.3 e minNeighbors=8.
                # Valores maiores tornam a detecção mais específica,
                # reduzindo falsos positivos, mas alguns rostos podem
                # deixar de ser detectados.

                cv2.putText(
                    quadro,
                    f"scale={escala} vizinhos={vizinhos}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.imshow(
                    "Haar em tempo real — q: proxima configuracao",
                    quadro
                )

                tecla = cv2.waitKey(1) & 0xFF

                if tecla == ord("q"):
                    break

            # A taxa é estimada pela quantidade de frames em que
            # pelo menos um rosto foi detectado.
            taxa_deteccao = (
                100.0 * frames_com_deteccao / total_frames
                if total_frames > 0
                else 0.0
            )

            print(
                f"Taxa de detecção estimada: "
                f"{taxa_deteccao:.2f}%"
            )

            print(
                "Informe o número de falsos positivos "
                "visíveis observados nesta configuração."
            )

            try:
                falsos_positivos = int(
                    input("Falsos positivos: ")
                )
            except ValueError:
                falsos_positivos = 0

            print(
                f"Falsos positivos visíveis: "
                f"{falsos_positivos}"
            )

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()