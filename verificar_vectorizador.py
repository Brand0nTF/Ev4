import json
import re
from pathlib import Path

from tensorflow.keras import layers

BASE_DIR = Path(__file__).resolve().parent
CLASES = ["bueno", "malo", "neutro"]
LARGO = 20

vocab = json.loads((BASE_DIR / "vocabulario.json").read_text(encoding="utf-8"))
x_test = json.loads((BASE_DIR / "x_test_completo.json").read_text(encoding="utf-8"))

vec_tf = layers.TextVectorization(
    max_tokens=2000,
    output_mode="int",
    output_sequence_length=LARGO,
    vocabulary=vocab,
)

indice = {palabra: i for i, palabra in enumerate(vocab)}
PUNT = re.compile(r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]""")


def vectorizar_sin_tf(texto: str):
    palabras = PUNT.sub("", texto.lower()).split()
    ids = [indice.get(p, 1) for p in palabras][:LARGO]
    return ids + [0] * (LARGO - len(ids))


def main():
    mismatches_xtest = 0
    for item in x_test:
        t = item["texto"]
        v_tf = vec_tf(t).numpy().tolist()
        v_py = vectorizar_sin_tf(t)
        if v_tf != v_py:
            mismatches_xtest += 1
            print(f"[MISMATCH X_test] {t}\n  TF: {v_tf}\n  PY: {v_py}")

    print(f"Equivalencia sobre X_test ({len(x_test)} textos): {len(x_test) - mismatches_xtest}/{len(x_test)} idénticos")

    casos_especiales = [
        "¡Excelente producto! ¿Lo volvería a comprar? Sí, 100%.",
        "Pésima atención: llegó roto, sucio y sin garantía...",
        "Ni bueno ni malo; cumple lo básico (3/5) - estándar.",
        "   Café y té: cafetera rápida, ¡súper útil!   ",
        "Me llegó el notebook con la pantalla rota, pésimo servicio",
        "Las zapatillas son cómodas y livianas, volvería a comprarlas",
        "El parlante suena normal, ni mejor ni peor que otros de su precio",
        "Qué excelente la plancha, se quemó al segundo uso, gracias por nada",
        "Tardó una eternidad en llegar pero la silla es muy firme y cómoda",
        "Ñandú, pingüino, árbol, camión, corazón, ¡genial!",
    ]

    mismatches_esp = 0
    resultados_casos = []
    for t in casos_especiales:
        v_tf = vec_tf(t).numpy().tolist()
        v_py = vectorizar_sin_tf(t)
        eq = v_tf == v_py
        if not eq:
            mismatches_esp += 1
        resultados_casos.append({"texto": t, "equivalente": eq, "tf": v_tf, "py": v_py})
        print(f"[{'OK' if eq else 'DIFF'}] {t}")
        if not eq:
            print(f"   TF: {v_tf}\n   PY: {v_py}")

    reporte = {
        "x_test_total": len(x_test),
        "x_test_identicos": len(x_test) - mismatches_xtest,
        "casos_especiales_total": len(casos_especiales),
        "casos_especiales_identicos": len(casos_especiales) - mismatches_esp,
        "casos": resultados_casos,
    }
    (BASE_DIR / "verificacion_vectorizador.json").write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
