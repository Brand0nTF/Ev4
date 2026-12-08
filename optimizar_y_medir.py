import csv
import gzip
import json
import os
import platform
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import tensorflow as tf
import tf2onnx
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(42)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "modelos"
ARTIFACTS_DIR.mkdir(exist_ok=True)

CLASES = ["bueno", "malo", "neutro"]
LARGO_SECUENCIA = 20
MAX_TOKENS = 2000
WARMUP_REPS = 30
BENCH_REPS = 300


def medir_latencia(fn, x, n=BENCH_REPS, warmup=WARMUP_REPS):
    for _ in range(warmup):
        fn(x)
    tiempos_ms = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(x)
        tiempos_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(tiempos_ms)), float(np.percentile(tiempos_ms, 95))


def tamano_archivo_kb(ruta: Path):
    raw_bytes = ruta.read_bytes()
    gz_bytes = gzip.compress(raw_bytes)
    return len(raw_bytes) / 1024.0, len(gz_bytes) / 1024.0


def calcular_sparsity_real(modelo_keras):
    ceros_mat, total_mat = 0, 0
    ceros_all, total_all = 0, 0
    for w in modelo_keras.get_weights():
        ceros_all += int(np.sum(w == 0))
        total_all += int(w.size)
        if w.ndim >= 2:
            ceros_mat += int(np.sum(w == 0))
            total_mat += int(w.size)
    return (
        ceros_mat / total_mat if total_mat else 0.0,
        ceros_all / total_all if total_all else 0.0,
    )


def podar_modelo(modelo_keras, sparsity):
    nuevos, masks = [], []
    for w in modelo_keras.get_weights():
        if w.ndim >= 2:
            umbral = np.quantile(np.abs(w), sparsity)
            mask = (np.abs(w) > umbral).astype("float32")
        else:
            mask = np.ones_like(w, dtype="float32")
        nuevos.append(w * mask)
        masks.append(mask)
    modelo_keras.set_weights(nuevos)
    return masks


def clonar_lote_fijo(modelo_origen):
    fijo = models.Sequential(
        [layers.Input(shape=(LARGO_SECUENCIA,), batch_size=1, dtype="int32")]
        + [type(layer).from_config(layer.get_config()) for layer in modelo_origen.layers]
    )
    fijo.set_weights(modelo_origen.get_weights())
    return fijo


def convertir_y_evaluar_tflite(modelo_fijo, nombre_archivo, X_test_np, y_test, optimizacion=None, float16=False):
    conv = tf.lite.TFLiteConverter.from_keras_model(modelo_fijo)
    if optimizacion is not None:
        conv.optimizations = [optimizacion]
    if float16:
        conv.target_spec.supported_types = [tf.float16]

    ruta = ARTIFACTS_DIR / nombre_archivo
    ruta.write_bytes(conv.convert())

    interprete = tf.lite.Interpreter(model_path=str(ruta), num_threads=1)
    interprete.allocate_tensors()
    i_in = interprete.get_input_details()[0]["index"]
    i_out = interprete.get_output_details()[0]["index"]

    def predecir_uno(x_uno):
        interprete.set_tensor(i_in, x_uno)
        interprete.invoke()
        return interprete.get_tensor(i_out)

    preds = []
    for i in range(len(X_test_np)):
        out = predecir_uno(X_test_np[i : i + 1])
        preds.append(int(np.argmax(out[0])))
    acc = float(np.mean(np.array(preds) == y_test))

    lat_media, lat_p95 = medir_latencia(predecir_uno, X_test_np[0:1])
    tam_kb, tam_gz_kb = tamano_archivo_kb(ruta)
    return {
        "ruta": str(ruta),
        "accuracy": acc,
        "tamano_kb": tam_kb,
        "tamano_gzip_kb": tam_gz_kb,
        "lat_media_ms": lat_media,
        "lat_p95_ms": lat_p95,
        "preds": preds,
    }


def main():
    print("1. Reconstruccion de datos y vectorizador (Evaluacion 3)")
    csv_path = BASE_DIR / "comentarios_productos.csv"
    with open(csv_path, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))

    textos = np.array([r["comentario"] for r in filas])
    y = np.array([CLASES.index(r["sentimiento"]) for r in filas])

    X_train_texto, X_test_texto, y_train, y_test = train_test_split(
        textos, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizador = layers.TextVectorization(
        max_tokens=MAX_TOKENS, output_mode="int", output_sequence_length=LARGO_SECUENCIA
    )
    vectorizador.adapt(X_train_texto)

    vocab = vectorizador.get_vocabulary()
    vocab_path = BASE_DIR / "vocabulario.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Vocabulario guardado en {vocab_path} ({len(vocab)} tokens)")

    _, X_ci_texto, _, y_ci = train_test_split(
        X_test_texto, y_test, test_size=60, random_state=42, stratify=y_test
    )
    ci_data = [
        {"texto": str(t), "sentimiento": CLASES[int(lbl)]}
        for t, lbl in zip(X_ci_texto, y_ci)
    ]
    (BASE_DIR / "x_test_ci.json").write_text(
        json.dumps(ci_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    x_test_full = [
        {"texto": str(t), "sentimiento": CLASES[int(lbl)], "tokens": vectorizador(t).numpy().tolist()}
        for t, lbl in zip(X_test_texto, y_test)
    ]
    (BASE_DIR / "x_test_completo.json").write_text(
        json.dumps(x_test_full, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    X_train = vectorizador(X_train_texto).numpy().astype(np.int32)
    X_test = vectorizador(X_test_texto).numpy().astype(np.int32)

    print("\n2. Linea Base (.keras y referencia TFLite float32)")
    ruta_keras = BASE_DIR / "modelo_resenas_unidad3.keras"
    modelo = tf.keras.models.load_model(ruta_keras)
    params_totales = int(modelo.count_params())

    _, acc_keras_eval = modelo.evaluate(X_test, y_test, verbose=0)
    probs_keras = modelo(X_test, training=False).numpy()
    preds_keras = np.argmax(probs_keras, axis=1)
    acc_keras = float(np.mean(preds_keras == y_test))

    x_uno_int32 = X_test[0:1]

    def predecir_keras_uno(x):
        return modelo(x, training=False).numpy()

    lat_keras_media, lat_keras_p95 = medir_latencia(predecir_keras_uno, x_uno_int32)
    tam_keras_kb, tam_keras_gz_kb = tamano_archivo_kb(ruta_keras)

    print(f"Parámetros totales: {params_totales}")
    print(f"Accuracy Keras X_test: {acc_keras:.4%} (evaluate: {acc_keras_eval:.4%})")
    print(f"Tamaño .keras: {tam_keras_kb:.2f} KB (gzip: {tam_keras_gz_kb:.2f} KB)")
    print(f"Latencia Keras (1 hilo): media={lat_keras_media:.3f} ms, p95={lat_keras_p95:.3f} ms")

    modelo_fijo = clonar_lote_fijo(modelo)
    res_tflite_f32 = convertir_y_evaluar_tflite(
        modelo_fijo, "modelo_float32.tflite", X_test, y_test, optimizacion=None
    )
    print(
        f"TFLite float32 -> acc={res_tflite_f32['accuracy']:.4%}, "
        f"tam={res_tflite_f32['tamano_kb']:.2f} KB (gz={res_tflite_f32['tamano_gzip_kb']:.2f} KB), "
        f"lat={res_tflite_f32['lat_media_ms']:.3f} ms, p95={res_tflite_f32['lat_p95_ms']:.3f} ms"
    )

    print("\n=== 3a. Cuantización TFLite (Dynamic Range y Float16) ===")
    res_tflite_dr = convertir_y_evaluar_tflite(
        modelo_fijo, "modelo_dr.tflite", X_test, y_test, optimizacion=tf.lite.Optimize.DEFAULT
    )
    print(
        f"TFLite Dynamic Range -> acc={res_tflite_dr['accuracy']:.4%}, "
        f"tam={res_tflite_dr['tamano_kb']:.2f} KB (gz={res_tflite_dr['tamano_gzip_kb']:.2f} KB), "
        f"lat={res_tflite_dr['lat_media_ms']:.3f} ms, p95={res_tflite_dr['lat_p95_ms']:.3f} ms"
    )

    res_tflite_fp16 = convertir_y_evaluar_tflite(
        modelo_fijo,
        "modelo_fp16.tflite",
        X_test,
        y_test,
        optimizacion=tf.lite.Optimize.DEFAULT,
        float16=True,
    )
    print(
        f"TFLite Float16 -> acc={res_tflite_fp16['accuracy']:.4%}, "
        f"tam={res_tflite_fp16['tamano_kb']:.2f} KB (gz={res_tflite_fp16['tamano_gzip_kb']:.2f} KB), "
        f"lat={res_tflite_fp16['lat_media_ms']:.3f} ms, p95={res_tflite_fp16['lat_p95_ms']:.3f} ms"
    )

    print("\n3b. Poda por magnitud con fine-tuning (50%, 80% y 95% regresión CI)")
    resultados_poda = {}
    for sparsity_pct in [50, 80, 95]:
        tf.keras.utils.set_random_seed(42)
        sp = sparsity_pct / 100.0
        podado = tf.keras.models.clone_model(modelo)
        podado.set_weights(modelo.get_weights())
        podado.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        masks = podar_modelo(podado, sp)
        _, acc_sin_ft = podado.evaluate(X_test, y_test, verbose=0)
        sp_mat_sin, sp_all_sin = calcular_sparsity_real(podado)

        if sparsity_pct in (50, 80):
            for _ in range(3):
                podado.fit(X_train, y_train, epochs=1, batch_size=32, verbose=0)
                podado.set_weights([w * m for w, m in zip(podado.get_weights(), masks)])
            _, acc_con_ft = podado.evaluate(X_test, y_test, verbose=0)
        else:
            acc_con_ft = acc_sin_ft

        sp_mat_con, sp_all_con = calcular_sparsity_real(podado)
        ruta_podado = ARTIFACTS_DIR / f"modelo_podado_{sparsity_pct}.keras"
        podado.save(ruta_podado)
        tam_p_kb, tam_p_gz_kb = tamano_archivo_kb(ruta_podado)

        def predecir_podado_uno(x, m=podado):
            return m(x, training=False).numpy()

        lat_p_media, lat_p_p95 = medir_latencia(predecir_podado_uno, x_uno_int32)
        resultados_poda[sparsity_pct] = {
            "ruta": str(ruta_podado),
            "acc_sin_ft": float(acc_sin_ft),
            "acc_con_ft": float(acc_con_ft),
            "sparsity_matrices": float(sp_mat_con),
            "sparsity_total": float(sp_all_con),
            "tamano_kb": tam_p_kb,
            "tamano_gzip_kb": tam_p_gz_kb,
            "lat_media_ms": lat_p_media,
            "lat_p95_ms": lat_p_p95,
        }
        print(
            f"Poda {sparsity_pct}% -> sin_ft={acc_sin_ft:.4%}, con_ft={acc_con_ft:.4%}, "
            f"sparsity_matrices={sp_mat_con:.2%}, sparsity_total={sp_all_con:.2%}, "
            f"tam={tam_p_kb:.2f} KB (gz={tam_p_gz_kb:.2f} KB), "
            f"lat={lat_p_media:.3f} ms, p95={lat_p_p95:.3f} ms"
        )

        if sparsity_pct == 95:
            @tf.function(input_signature=[tf.TensorSpec((None, LARGO_SECUENCIA), tf.int32, name="entrada")])
            def fn_podado95(x):
                return podado(x)

            ruta_onnx_95 = ARTIFACTS_DIR / "modelo_podado_95.onnx"
            tf2onnx.convert.from_function(
                fn_podado95,
                input_signature=fn_podado95.input_signature,
                opset=17,
                output_path=str(ruta_onnx_95),
            )

    print("\n=== 3c. Conversión a ONNX y ejecución con ONNX Runtime ===")
    @tf.function(input_signature=[tf.TensorSpec((None, LARGO_SECUENCIA), tf.int32, name="entrada")])
    def fn_onnx(x):
        return modelo(x)

    ruta_onnx = ARTIFACTS_DIR / "modelo.onnx"
    tf2onnx.convert.from_function(
        fn_onnx,
        input_signature=fn_onnx.input_signature,
        opset=17,
        output_path=str(ruta_onnx),
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sesion = ort.InferenceSession(str(ruta_onnx), opts, providers=["CPUExecutionProvider"])

    probs_onnx = sesion.run(None, {"entrada": X_test})[0]
    preds_onnx = np.argmax(probs_onnx, axis=1)
    misma_clase_all = bool(np.all(preds_onnx == preds_keras))
    max_diff_prob = float(np.max(np.abs(probs_onnx - probs_keras)))
    acc_onnx = float(np.mean(preds_onnx == y_test))

    def predecir_onnx_uno(x):
        return sesion.run(None, {"entrada": x})[0]

    lat_onnx_media, lat_onnx_p95 = medir_latencia(predecir_onnx_uno, x_uno_int32)
    tam_onnx_kb, tam_onnx_gz_kb = tamano_archivo_kb(ruta_onnx)

    print(
        f"ONNX Runtime -> acc={acc_onnx:.4%}, misma_clase_que_keras={misma_clase_all}, "
        f"max_diff_prob={max_diff_prob:.2e}, tam={tam_onnx_kb:.2f} KB (gz={tam_onnx_gz_kb:.2f} KB), "
        f"lat={lat_onnx_media:.3f} ms, p95={lat_onnx_p95:.3f} ms"
    )

    ruta_onnx_q = ARTIFACTS_DIR / "modelo_int8.onnx"
    quantize_dynamic(str(ruta_onnx), str(ruta_onnx_q), weight_type=QuantType.QUInt8)
    sesion_q = ort.InferenceSession(str(ruta_onnx_q), opts, providers=["CPUExecutionProvider"])
    probs_onnx_q = sesion_q.run(None, {"entrada": X_test})[0]
    preds_onnx_q = np.argmax(probs_onnx_q, axis=1)
    misma_clase_q = bool(np.all(preds_onnx_q == preds_keras))
    max_diff_prob_q = float(np.max(np.abs(probs_onnx_q - probs_keras)))
    acc_onnx_q = float(np.mean(preds_onnx_q == y_test))

    def predecir_onnx_q_uno(x):
        return sesion_q.run(None, {"entrada": x})[0]

    lat_onnx_q_media, lat_onnx_q_p95 = medir_latencia(predecir_onnx_q_uno, x_uno_int32)
    tam_onnx_q_kb, tam_onnx_q_gz_kb = tamano_archivo_kb(ruta_onnx_q)

    print(
        f"ONNX Runtime int8 -> acc={acc_onnx_q:.4%}, misma_clase_que_keras={misma_clase_q}, "
        f"max_diff_prob={max_diff_prob_q:.2e}, tam={tam_onnx_q_kb:.2f} KB (gz={tam_onnx_q_gz_kb:.2f} KB), "
        f"lat={lat_onnx_q_media:.3f} ms, p95={lat_onnx_q_p95:.3f} ms"
    )

    resumen = {
        "entorno": {
            "python": platform.python_version(),
            "sistema_operativo": f"{platform.system()} {platform.release()} ({platform.version()})",
            "procesador": platform.processor(),
            "tensorflow": tf.__version__,
            "onnxruntime": ort.__version__,
            "tf2onnx": tf2onnx.__version__,
            "numpy": np.__version__,
            "warmup_reps": WARMUP_REPS,
            "bench_reps": BENCH_REPS,
            "hilos_cpu": 1,
        },
        "linea_base": {
            "parametros_totales": params_totales,
            "accuracy": acc_keras,
            "tamano_kb": tam_keras_kb,
            "tamano_gzip_kb": tam_keras_gz_kb,
            "lat_media_ms": lat_keras_media,
            "lat_p95_ms": lat_keras_p95,
        },
        "tflite_float32": {k: v for k, v in res_tflite_f32.items() if k != "preds"},
        "tflite_dynamic_range": {k: v for k, v in res_tflite_dr.items() if k != "preds"},
        "tflite_float16": {k: v for k, v in res_tflite_fp16.items() if k != "preds"},
        "poda": resultados_poda,
        "onnx": {
            "ruta": str(ruta_onnx),
            "accuracy": acc_onnx,
            "misma_clase_que_keras": misma_clase_all,
            "max_diff_prob": max_diff_prob,
            "tamano_kb": tam_onnx_kb,
            "tamano_gzip_kb": tam_onnx_gz_kb,
            "lat_media_ms": lat_onnx_media,
            "lat_p95_ms": lat_onnx_p95,
        },
        "onnx_int8": {
            "ruta": str(ruta_onnx_q),
            "accuracy": acc_onnx_q,
            "misma_clase_que_keras": misma_clase_q,
            "max_diff_prob": max_diff_prob_q,
            "tamano_kb": tam_onnx_q_kb,
            "tamano_gzip_kb": tam_onnx_q_gz_kb,
            "lat_media_ms": lat_onnx_q_media,
            "lat_p95_ms": lat_onnx_q_p95,
        },
    }

    (BASE_DIR / "resultados_experimentos.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nResultados guardados en resultados_experimentos.json")


if __name__ == "__main__":
    main()
