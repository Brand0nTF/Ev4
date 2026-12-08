import json
import os
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app import CLASES, MODELO_PATH, app

BASE_DIR = Path(__file__).resolve().parent
cliente = TestClient(app)

ACC_MIN = 0.975
LAT_P95_MAX_MS = 20.0
TAM_MAX_KB = 81.12

CASOS_CI = json.loads((BASE_DIR / "x_test_ci.json").read_text(encoding="utf-8"))


def pedir(texto: str):
    return cliente.post("/clasificar", json={"texto": texto})


def test_salud():
    resp = cliente.get("/salud")
    assert resp.status_code == 200
    data = resp.json()
    assert data["estado"] == "ok"
    assert set(data["clases"]) == set(CLASES)


def test_formato():
    resp = pedir("excelente producto, llegó muy rápido y funciona perfecto")
    assert resp.status_code == 200
    r = resp.json()
    assert r["clase"] in CLASES
    assert set(r["probabilidades"].keys()) == set(CLASES)
    assert abs(sum(r["probabilidades"].values()) - 1.0) < 1e-2


def test_entradas_invalidas_rechazadas():
    assert cliente.post("/clasificar", json={"texto": ""}).status_code == 422
    assert cliente.post("/clasificar", json={"texto": "   \t\n  "}).status_code == 422
    assert cliente.post("/clasificar", json={}).status_code == 422
    assert cliente.post("/clasificar", json={"texto": "x" * 1001}).status_code == 422


def test_accuracy_minima():
    aciertos = []
    for item in CASOS_CI:
        resp = pedir(item["texto"])
        assert resp.status_code == 200
        aciertos.append(resp.json()["clase"] == item["sentimiento"])
    acc = float(np.mean(aciertos))
    assert acc >= ACC_MIN, f"Regresión de calidad: accuracy={acc:.4f} < {ACC_MIN}"


def test_latencia_p95():
    for _ in range(20):
        pedir("producto normal, cumple lo esperado")
    tiempos_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        resp = pedir("producto regular, nada especial")
        assert resp.status_code == 200
        tiempos_ms.append((time.perf_counter() - t0) * 1000.0)
    p95 = float(np.percentile(tiempos_ms, 95))
    assert p95 <= LAT_P95_MAX_MS, f"Regresión de latencia: p95={p95:.2f} ms > {LAT_P95_MAX_MS} ms"


def test_tamano_modelo():
    tam_kb = os.path.getsize(MODELO_PATH) / 1024.0
    assert tam_kb <= TAM_MAX_KB, f"Regresión de tamaño: {tam_kb:.2f} KB > {TAM_MAX_KB} KB"
