# Evaluación Sumativa 4 - Clasificador de Comentarios en Producción

**Integrantes:** Renato Benavente, Brandon Torres  
**Asignatura:** Machine Learning - INACAP  
**Modelo en producción:** `modelos/modelo_int8.onnx` (LSTM cuantizada dinámicamente a int8 con ONNX Runtime)

## Estructura del proyecto

- `app.py`: Servicio FastAPI (`GET /salud` y `POST /clasificar`) sin dependencia de TensorFlow.
- `vocabulario.json`: Vocabulario exportado desde `TextVectorization` (448 tokens).
- `modelos/modelo_int8.onnx`: Modelo elegido para producción (47.86 KB, 99.58% accuracy, p95 ~0.12 ms).
- `modelos/modelo_podado_95.onnx`: Modelo podado al 95% usado para simular regresión en CI.
- `test_servicio.py`: Pruebas automáticas de formato, entradas inválidas, accuracy (`x_test_ci.json`), latencia p95 y tamaño.
- `.github/workflows/ci.yml`: Pipeline de GitHub Actions que ejecuta `pytest -v` en cada `push` y `pull_request`.
- `optimizar_y_medir.py`: Script reproducible de línea base, cuantización TFLite, poda con fine-tuning y exportación ONNX.
- `verificar_vectorizador.py`: Verifica equivalencia 100% entre `TextVectorization` y la vectorización sin TensorFlow.

## Cómo ejecutar el servicio localmente

Desde PowerShell, ejecuta estos comandos en la carpeta del proyecto:

```powershell
Set-Location "D:\INACAP\SEMESTRE 8\MACHINE\Evaluacion4ML_entregable"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

### Probar endpoints

```bash
curl http://127.0.0.1:8000/salud
curl -X POST http://127.0.0.1:8000/clasificar -H "Content-Type: application/json" -d "{\"texto\": \"Excelente producto, llegó rápido\"}"
```

## Cómo ejecutar las pruebas automáticas (CI local)

Ejecución exitosa (modelo de producción):
```bash
pytest -v
```

Simulación de regresión (modelo podado al 95%):
```powershell
$env:MODELO_PATH = "modelos/modelo_podado_95.onnx"
pytest -v
```
