import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
res = json.loads((BASE_DIR / "resultados_experimentos.json").read_text(encoding="utf-8"))

variantes = [
    "Base\n(.keras)",
    "TFLite\nfloat32",
    "TFLite\nDyn. Range",
    "TFLite\nfloat16",
    "Poda 50%\n+ FT",
    "Poda 80%\n+ FT",
    "ONNX\nfloat32",
    "ONNX\nint8",
]

accs = [
    res["linea_base"]["accuracy"] * 100,
    res["tflite_float32"]["accuracy"] * 100,
    res["tflite_dynamic_range"]["accuracy"] * 100,
    res["tflite_float16"]["accuracy"] * 100,
    res["poda"]["50"]["acc_con_ft"] * 100,
    res["poda"]["80"]["acc_con_ft"] * 100,
    res["onnx"]["accuracy"] * 100,
    res["onnx_int8"]["accuracy"] * 100,
]

tamanos = [
    res["linea_base"]["tamano_kb"],
    res["tflite_float32"]["tamano_kb"],
    res["tflite_dynamic_range"]["tamano_kb"],
    res["tflite_float16"]["tamano_kb"],
    res["poda"]["50"]["tamano_kb"],
    res["poda"]["80"]["tamano_kb"],
    res["onnx"]["tamano_kb"],
    res["onnx_int8"]["tamano_kb"],
]

tamanos_gz = [
    res["linea_base"]["tamano_gzip_kb"],
    res["tflite_float32"]["tamano_gzip_kb"],
    res["tflite_dynamic_range"]["tamano_gzip_kb"],
    res["tflite_float16"]["tamano_gzip_kb"],
    res["poda"]["50"]["tamano_gzip_kb"],
    res["poda"]["80"]["tamano_gzip_kb"],
    res["onnx"]["tamano_gzip_kb"],
    res["onnx_int8"]["tamano_gzip_kb"],
]

p95s = [
    res["linea_base"]["lat_p95_ms"],
    res["tflite_float32"]["lat_p95_ms"],
    res["tflite_dynamic_range"]["lat_p95_ms"],
    res["tflite_float16"]["lat_p95_ms"],
    res["poda"]["50"]["lat_p95_ms"],
    res["poda"]["80"]["lat_p95_ms"],
    res["onnx"]["lat_p95_ms"],
    res["onnx_int8"]["lat_p95_ms"],
]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
x = np.arange(len(variantes))
w = 0.38

axes[0].bar(x - w / 2, tamanos, width=w, label="Disco (KB)", color="#2B5B84")
axes[0].bar(x + w / 2, tamanos_gz, width=w, label="Gzip (KB)", color="#6BAED6")
axes[0].axhline(res["tflite_float32"]["tamano_kb"] * 0.5, color="#D62728", linestyle="--", linewidth=1.2, label="Umbral 50% TFLite f32 (81.1 KB)")
axes[0].set_title("Tamaño del artefacto (KB)", fontweight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels(variantes, fontsize=7.5)
axes[0].set_ylabel("KB")
axes[0].set_ylim(0, 590)
axes[0].legend(fontsize=7.5, loc="upper right")
axes[0].grid(axis="y", alpha=0.3)


colors_lat = ["#C44E52" if v > 20 else "#2CA02C" for v in p95s]
bars = axes[1].bar(x, p95s, color=colors_lat)
axes[1].axhline(20.0, color="#D62728", linestyle="--", linewidth=1.2, label="Umbral máximo (20 ms)")
axes[1].set_yscale("log")
axes[1].set_ylim(0.02, 220)
axes[1].set_title("Latencia p95 (ms, escala log)", fontweight="bold")
axes[1].set_xticks(x)
axes[1].set_xticklabels(variantes, fontsize=7.5)
axes[1].set_ylabel("ms (escala log)")
axes[1].legend(fontsize=7.5, loc="upper right")
axes[1].grid(axis="y", alpha=0.3)
for bar, val in zip(bars, p95s):
    axes[1].text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:.2f}" if val < 1 else f"{val:.1f}", ha="center", va="bottom", fontsize=7)


colors_acc = ["#2CA02C" if a >= 97.58 else "#C44E52" for a in accs]
bars_acc = axes[2].bar(x, accs, color=colors_acc)
axes[2].axhline(97.58, color="#D62728", linestyle="--", linewidth=1.2, label="Umbral mínimo (97.58%)")
axes[2].set_ylim(95, 100.5)
axes[2].set_title("Accuracy en X_test (%)", fontweight="bold")
axes[2].set_xticks(x)
axes[2].set_xticklabels(variantes, fontsize=7.5)
axes[2].set_ylabel("Accuracy (%)")
axes[2].legend(fontsize=7.5, loc="lower left")
axes[2].grid(axis="y", alpha=0.3)
for bar, val in zip(bars_acc, accs):
    axes[2].text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}%", ha="center", va="bottom", fontsize=7)

plt.tight_layout()
out_path = BASE_DIR / "graficos_comparacion.png"
plt.savefig(out_path, dpi=200)
print(f"Gráfico guardado en {out_path}")
