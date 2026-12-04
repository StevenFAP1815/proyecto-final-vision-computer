# Reconocimiento visual de instrumental dental

Aplicación web que, a partir de una fotografía tomada con la cámara del dispositivo, reconoce cinco instrumentos de odontología y despliega su ficha: uso, material, esterilización, precauciones y mantenimiento. Está pensada como apoyo para estudiantes de odontología y personal nuevo de clínica, que todavía no identifican el instrumental a simple vista.

**Aplicación:** https://stevenfap1815.github.io/proyecto-final-vision-computer/app/

## Estructura

| Carpeta | Contenido |
|---|---|
| `app/` | Aplicación web (HTML, CSS, JavaScript) con inferencia en el navegador. |
| `products/` | Base de fichas de los instrumentos (`products.json`) y su esquema. |
| `dataset/` | Protocolo de captura, etiquetas por video (`labels.csv`), conteo por clase y partición. |
| `scripts/` | Preparación del dataset, entrenamiento, calibración del umbral y exportación. |
| `src/` | Código compartido: configuración, preprocesamiento, aumento de datos y modelo. |
| `models/` | Modelo entrenado (PyTorch y ONNX), umbral y configuración de la aplicación. |
| `results/` | Curvas de entrenamiento y calibración del umbral. |

Cada carpeta tiene un README con el detalle.

## Reproducir el proyecto

Requisitos: Python 3.13 y ffmpeg.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Los videos originales (1,47 GB) no están en el repositorio. Con ellos en una carpeta:

```
python scripts/create_labels.py --videos-dir <carpeta de los videos>
python scripts/extract_frames.py --videos-dir <carpeta de los videos>
python scripts/check_dataset.py
python -m scripts.train
python -m scripts.calibrate_threshold
python -m scripts.export_onnx
```

Pruebas sobre el conjunto de prueba (resultados en `results/`):

```
python -m scripts.evaluate
python -m scripts.baseline_embeddings
python -m scripts.latency
python -m scripts.robustness
python -m scripts.error_analysis
```

Para usar la aplicación en local:

```
python -m http.server 8000
```

y abrir `http://localhost:8000/app/`.

## Licencias de terceros

- MobileNetV3-Large y torchvision: código con licencia BSD-3-Clause. Los pesos preentrenados provienen de ImageNet, cuyos términos limitan su uso a investigación y educación sin fines comerciales.
- ONNX Runtime Web: Microsoft (licencia MIT).
