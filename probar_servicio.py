import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

BASE_DIR = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8010"

COMENTARIOS_EV3 = [
    ("Me llegó el notebook con la pantalla rota, pésimo servicio", "malo"),
    ("Las zapatillas son cómodas y livianas, volvería a comprarlas", "bueno"),
    ("El parlante suena normal, ni mejor ni peor que otros de su precio", "neutro"),
    ("Qué excelente la plancha, se quemó al segundo uso, gracias por nada", "malo"),
    ("Tardó una eternidad en llegar pero la silla es muy firme y cómoda", "bueno"),
]


def main():
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8010"],
        cwd=str(BASE_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                r = httpx.get(f"{URL}/salud", timeout=1.0)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.25)

        salud_resp = httpx.get(f"{URL}/salud", timeout=2.0)
        print(f"GET /salud -> {salud_resp.status_code}: {salud_resp.json()}")

        ejemplos_validos = []
        for texto, esperado in COMENTARIOS_EV3:
            r = httpx.post(f"{URL}/clasificar", json={"texto": texto}, timeout=2.0)
            data = r.json()
            ejemplos_validos.append(
                {
                    "texto": texto,
                    "esperado": esperado,
                    "status_code": r.status_code,
                    "respuesta": data,
                }
            )
            print(f"POST /clasificar ({r.status_code}) [esp={esperado} -> pred={data['clase']}] {data['probabilidades']} | {texto}")

        casos_invalidos_input = [
            {"label": "texto_vacio", "payload": {"texto": ""}},
            {"label": "solo_espacios", "payload": {"texto": "    \t\n  "}},
            {"label": "sin_campo_texto", "payload": {"comentario": "hola"}},
            {"label": "excede_1000_caracteres", "payload": {"texto": "a" * 1001}},
        ]
        ejemplos_invalidos = []
        for caso in casos_invalidos_input:
            r = httpx.post(f"{URL}/clasificar", json=caso["payload"], timeout=2.0)
            ejemplos_invalidos.append(
                {
                    "caso": caso["label"],
                    "status_code": r.status_code,
                    "respuesta": r.json(),
                }
            )
            print(f"POST /clasificar invalido ({caso['label']}) -> {r.status_code}")

        evidencia = {
            "salud": {"status_code": salud_resp.status_code, "respuesta": salud_resp.json()},
            "comentarios_ev3": ejemplos_validos,
            "entradas_invalidas": ejemplos_invalidos,
        }
        (BASE_DIR / "resultados_servicio.json").write_text(
            json.dumps(evidencia, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
