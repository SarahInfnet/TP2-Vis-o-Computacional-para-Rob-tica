from __future__ import annotations

import time
from pathlib import Path

import cv2
import face_recognition
import numpy as np


def carregar_rostos(pasta: Path):
    codificacoes = []
    nomes = []

    # Cada subpasta representa uma identidade cadastrada.
    pessoas = sorted(
        caminho
        for caminho in pasta.iterdir()
        if caminho.is_dir()
    )

    for pasta_pessoa in pessoas:
        nome = pasta_pessoa.name

        for caminho in pasta_pessoa.glob("*.*"):
            imagem = face_recognition.load_image_file(
                str(caminho)
            )

            rostos = face_recognition.face_encodings(
                imagem
            )

            if rostos:
                codificacoes.append(rostos[0])
                nomes.append(nome)

                print(
                    f"Imagem cadastrada: {caminho.name} "
                    f"-> {nome}"
                )

    return codificacoes, nomes


def main() -> None:
    pasta = Path("dados/faces_treino")

    if not pasta.exists():
        raise FileNotFoundError(
            "Pasta de rostos cadastrados não encontrada."
        )

    codificacoes_conhecidas, nomes_conhecidos = (
        carregar_rostos(pasta)
    )

    # Verifica se existem pelo menos 3 identidades diferentes.
    identidades = set(nomes_conhecidos)

    if len(identidades) < 3:
        raise RuntimeError(
            "Cadastre pelo menos 3 identidades."
        )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError(
            "Câmera indisponível ou sem permissão."
        )

    total_tempo = 0.0
    total_frames = 0

    try:
        while True:
            ok, quadro = camera.read()

            if not ok:
                break

            # Início da medição da inferência do frame.
            inicio = time.perf_counter()

            rgb = cv2.cvtColor(
                quadro,
                cv2.COLOR_BGR2RGB
            )

            localizacoes = face_recognition.face_locations(
                rgb
            )

            codificacoes = face_recognition.face_encodings(
                rgb,
                localizacoes
            )

            for (
                topo,
                direita,
                baixo,
                esquerda
            ), codificacao in zip(
                localizacoes,
                codificacoes
            ):
                nome = "desconhecido"

                distancias = face_recognition.face_distance(
                    codificacoes_conhecidas,
                    codificacao
                )

                if len(distancias) > 0:
                    indice = np.argmin(distancias)

                    if distancias[indice] < 0.6:
                        nome = nomes_conhecidos[indice]

                cv2.rectangle(
                    quadro,
                    (esquerda, topo),
                    (direita, baixo),
                    (40, 210, 40),
                    2
                )

                cv2.putText(
                    quadro,
                    nome,
                    (esquerda, max(25, topo - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (40, 210, 40),
                    2,
                    cv2.LINE_AA
                )

            fim = time.perf_counter()

            # Tempo de inferência do frame em milissegundos.
            tempo_ms = (
                fim - inicio
            ) * 1000

            total_tempo += tempo_ms
            total_frames += 1

            media_ms = (
                total_tempo / total_frames
            )

            print(
                f"Tempo médio de inferência: "
                f"{media_ms:.2f} ms"
            )

            cv2.putText(
                quadro,
                f"Latencia media: {media_ms:.1f} ms",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )


            cv2.imshow(
                "Reconhecimento facial — q: sair",
                quadro
            )

            if (
                cv2.waitKey(1) & 0xFF
                == ord("q")
            ):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()