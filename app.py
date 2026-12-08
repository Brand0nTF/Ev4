import json
import os
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent
MODELO_PATH = Path(os.getenv("MODELO_PATH", str(BASE_DIR / "modelos" / "modelo_int8.onnx")))
VOCAB_PATH = Path(os.getenv("VOCAB_PATH", str(BASE_DIR / "vocabulario.json")))

CLASES = ["bueno", "malo", "neutro"]
LARGO = 20

vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
indice = {palabra: i for i, palabra in enumerate(vocab)}
PUNT = re.compile(r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]""")


def vectorizar(texto: str) -> np.ndarray:
    """Replica TextVectorization(max_tokens=2000, output_mode='int', output_sequence_length=20)."""
    palabras = PUNT.sub("", texto.lower()).split()
    ids = [indice.get(p, 1) for p in palabras][:LARGO]
    return np.array([ids + [0] * (LARGO - len(ids))], dtype=np.int32)


opciones = ort.SessionOptions()
opciones.intra_op_num_threads = 1
opciones.inter_op_num_threads = 1
sesion = ort.InferenceSession(
    str(MODELO_PATH), opciones, providers=["CPUExecutionProvider"]
)

app = FastAPI(
    title="Clasificador de comentarios de productos",
    description="API de inferencia en produccion basada en LSTM cuantizada a ONNX int8.",
    version="1.0.0",
)


class Comentario(BaseModel):
    texto: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Texto del comentario a clasificar.",
    )

    @field_validator("texto")
    @classmethod
    def no_solo_espacios(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("El comentario no puede estar vacio ni contener solo espacios.")
        return valor


@app.get("/salud")
def salud():
    return {
        "estado": "ok",
        "modelo": MODELO_PATH.name,
        "clases": CLASES,
    }


@app.post("/clasificar")
def clasificar(c: Comentario):
    entrada = vectorizar(c.texto)
    probs = sesion.run(None, {"entrada": entrada})[0][0]
    return {
        "clase": CLASES[int(np.argmax(probs))],
        "probabilidades": {k: round(float(v), 4) for k, v in zip(CLASES, probs)},
    }
