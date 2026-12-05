# Reconocimiento visual de instrumental dental

Aplicación web que, a partir de una fotografía tomada con la cámara del dispositivo, reconoce cinco instrumentos de odontología y despliega su ficha: uso, material, esterilización, precauciones y mantenimiento. Está pensada como apoyo para estudiantes de odontología y personal nuevo de clínica, que todavía no identifican el instrumental a simple vista.

**Aplicación:** https://stevenfap1815.github.io/proyecto-final-vision-computer/app/

## Estructura

| Carpeta | Contenido |
|---|---|
| `app/` | Aplicación web (HTML, CSS, JavaScript) con inferencia en el navegador. |
| `products/` | Base de fichas de los instrumentos (`products.json`) y su esquema. |
| `dataset/` | Protocolo de captura, etiquetas por video (`labels.csv`), conteo por clase y partición. |
| `scripts/` | Preparación del dataset, entrenamiento, calibración del umbral, exportación y pruebas. |
| `src/` | Código compartido: configuración, preprocesamiento, aumento de datos, modelo e inferencia. |
| `models/` | Modelo entrenado (PyTorch y ONNX), umbral y configuración de la aplicación. |
| `results/` | Entrenamiento, umbral, métricas en prueba, línea base, latencia, robustez, análisis de errores y prueba en el teléfono. |
| `report/` | Informe técnico e informe ejecutivo (PDF y Word) con sus figuras. |

Cada carpeta tiene un README con el detalle. Los resultados principales están en [`results/README.md`](results/README.md).

## Qué contiene el repositorio y qué no

| Elemento | Dónde | En el repositorio |
|---|---|---|
| Pesos del modelo | `models/model.pt` (PyTorch, 17 MB) y `models/model.onnx` (aplicación, 17 MB) | Sí |
| Umbral y configuración de la aplicación | `models/threshold.json`, `models/model_config.json` | Sí |
| Base de fichas | `products/products.json` | Sí |
| Etiquetas y conteo del dataset | `dataset/labels.csv`, `dataset/counts.csv` | Sí |
| Videos originales (40, 1,47 GB) y fotogramas | `data/` | No (tamaño y privacidad del lugar de grabación) |

La aplicación y los pesos funcionan sin los videos. Los videos solo hacen falta para volver a extraer los fotogramas, entrenar y repetir las pruebas.

## Reproducir el proyecto

Requisitos: Python 3.13 y ffmpeg (probado con 9.0). Las versiones exactas de las librerías están fijadas en `requirements.txt`. La semilla aleatoria (42) está fijada en `src/config.py`.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Con los videos originales en una carpeta:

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

y abrir `http://localhost:8000/app/`. La cámara del navegador solo funciona en `localhost` o con HTTPS; desde otro dispositivo de la red local se puede usar la subida de imagen o la versión publicada.

El entrenamiento tarda unos 16 minutos en la CPU de un portátil (Intel i5-1135G7). Por el no determinismo de algunas operaciones de PyTorch, un nuevo entrenamiento puede dar cifras ligeramente distintas; los pesos publicados son los que producen los resultados de `results/`.

## Privacidad

Los videos no muestran personas y no se publican. Las capturas del teléfono incluidas en `results/` no muestran rostros ni tienen metadatos de ubicación. La aplicación analiza la foto en el navegador y no la envía a ningún servidor. Detalle en [`dataset/README.md`](dataset/README.md#privacidad).

## Licencias de terceros

| Componente | Uso | Licencia |
|---|---|---|
| PyTorch, torchvision | Entrenamiento y modelo MobileNetV3-Large | BSD-3-Clause |
| Pesos preentrenados de ImageNet | Punto de partida del modelo | Términos de ImageNet: uso no comercial, investigación y educación |
| ONNX, ONNX Runtime, ONNX Runtime Web | Exportación e inferencia (Python y navegador) | Apache-2.0 (ONNX), MIT (ONNX Runtime) |
| NumPy, scikit-learn | Cálculo y métricas | BSD-3-Clause |
| Pillow | Lectura y edición de imágenes | MIT-CMU |
| Matplotlib | Figuras | Licencia de Matplotlib (basada en PSF) |
| FFmpeg | Extracción de fotogramas (herramienta externa, no se distribuye) | LGPL-2.1 o posterior / GPL |
| jsDelivr | CDN desde el que la aplicación carga ONNX Runtime Web | Servicio público gratuito |

Los textos de las fichas son redacción propia a partir de las fuentes citadas en cada producto (`products/products.json`, campo `sources`).
