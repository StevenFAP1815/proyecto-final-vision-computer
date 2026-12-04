# Modelo de reconocimiento

| Archivo | Contenido |
|---|---|
| `model.pt` | Pesos entrenados en PyTorch (`state_dict`). |
| `model.onnx` | Modelo exportado a ONNX, con softmax incluido. Es el que usa la aplicación. |
| `threshold.json` | Umbral de confianza y su calibración en validación. |
| `model_config.json` | Clases, tamaño de entrada, normalización, color de relleno y umbral, leídos por la aplicación. |

## Enfoque

Clasificación de imágenes con **transfer learning**: una red convolucional preentrenada en ImageNet (1,28 millones de imágenes de 1000 categorías) se ajusta a las cinco clases de la aplicación. Las primeras capas de la red ya detectan bordes, texturas y formas generales; el ajuste solo tiene que aprender qué combinación de esas formas distingue cada instrumento. Por eso funciona con unas 60 imágenes por clase, cuando entrenar una red desde cero exigiría miles.

## Arquitectura: MobileNetV3-Large

Cifras de ImageNet según la documentación de torchvision (pesos preentrenados de cada modelo):

| Alternativa | Parámetros | Operaciones (GFLOPs) | Exactitud top-1 en ImageNet | Decisión |
|---|---:|---:|---:|---|
| **MobileNetV3-Large** | 5,5 M | 0,22 | 75,3 % | **Elegida:** el menor costo de cómputo, pensada para teléfonos. |
| EfficientNet-B0 | 5,3 M | 0,39 | 77,7 % | Algo más precisa en ImageNet, pero con casi el doble de operaciones por imagen. |
| ResNet-18 | 11,7 M | 1,81 | 69,8 % | Más pesada y menos precisa. |
| ViT-B/16 (transformer) | 86,6 M | 17,6 | 81,1 % | Ochenta veces más operaciones; necesita más datos para ajustarse. |

Enfoques descartados:

- **Detección (p. ej. YOLO):** exige dibujar un recuadro alrededor del instrumento en cada imagen de entrenamiento. La aplicación supone un instrumento por foto, así que basta con clasificar la imagen completa.
- **Embeddings + similitud (p. ej. DINOv2, CLIP):** no requiere entrenamiento, pero los modelos son más pesados. Se reserva como línea base de comparación.

MobileNetV3 fue diseñada para teléfonos: usa convoluciones separables en profundidad (*depthwise separable*), que dividen una convolución en un filtrado por canal y una combinación de canales, con muchas menos operaciones. Esto permite ejecutarla en el navegador del teléfono dentro del objetivo de respuesta de menos de 2 s.

La última capa (1000 salidas de ImageNet) se reemplaza por una capa lineal de cinco salidas. La función softmax convierte esas cinco salidas en probabilidades que suman 1; la mayor es la **confianza** de la predicción.

## Preprocesamiento

Idéntico en entrenamiento, validación, prueba y aplicación (`src/data.py`, `app/app.js`):

1. Relleno hasta un cuadrado con el color medio de ImageNet. Los fotogramas son verticales u horizontales; un recorte central podría dejar fuera un instrumento no centrado.
2. Redimensionado a 224 × 224 píxeles, el tamaño con el que se preentrenó la red.
3. Normalización con la media y la desviación estándar de ImageNet, la escala de entrada que espera la red preentrenada.

En entrenamiento se añade el aumento de datos descrito en `dataset/README.md`.

## Entrenamiento

```
python -m scripts.train
```

| Hiperparámetro | Valor | Motivo |
|---|---|---|
| Ajuste | Toda la red | Con imágenes tan distintas de ImageNet, ajustar también las capas convolucionales mejora la adaptación. |
| Tasa de aprendizaje | 1e-4 en la red preentrenada · 1e-3 en la capa nueva | La capa nueva parte de pesos aleatorios y necesita pasos grandes; la red preentrenada solo necesita ajustes pequeños para no perder lo aprendido. |
| Optimizador | AdamW, decaimiento de pesos 1e-4 | Adapta el paso por parámetro; el decaimiento de pesos reduce el sobreajuste. |
| Programación | Coseno, 15 épocas | Reduce la tasa de aprendizaje gradualmente hasta el final. |
| Lote | 32 imágenes | Cabe en la memoria de un portátil sin GPU. |
| Pérdida | Entropía cruzada | Estándar para clasificación con softmax. |
| Semilla | 42 | Hace repetible el orden de los datos, el aumento y la inicialización. |
| Selección | Época con menor pérdida en validación (clases de la app) | La prueba no se usa para ninguna decisión. |

Resultado (CPU Intel i5-1135G7, 16 minutos): la mejor época fue la 15, con exactitud de **94 % en entrenamiento y 66 % en validación**. Las curvas están en `results/training/curves.png` y los valores por época en `results/training/history.csv`.

La distancia entre ambas curvas indica que el modelo aprende bien las condiciones del entrenamiento (luz cálida, fondo negro) pero generaliza de forma parcial a las de validación (luz combinada, fondo azul).

## Umbral de confianza

```
python -m scripts.calibrate_threshold
```

La confianza es la probabilidad más alta de la softmax. Para cada umbral entre 0,00 y 1,00 se calculan en validación:

- la proporción de imágenes de las cinco clases que el modelo acepta **y** clasifica bien;
- la proporción de imágenes de obj05 (objeto desconocido) que rechaza.

Se elige el umbral que maximiza el promedio de ambas, sin usar el conjunto de prueba.

**Umbral elegido: 0,82.** Con él, en validación se rechaza el 85 % de las imágenes de obj05 y se aceptan correctamente el 27 % de las imágenes conocidas. El promedio varía poco entre 0,58 y 0,85 (de 0,54 a 0,56): el modelo asigna confianzas parecidas a los objetos conocidos y al desconocido, por lo que ningún umbral separa bien ambos grupos. La gráfica está en `results/threshold/threshold.png` y el barrido completo en `results/threshold/threshold_sweep.csv`.

## Exportación para la aplicación

```
python -m scripts.export_onnx
```

El modelo se exporta a **ONNX** (formato abierto de redes neuronales) con la softmax incluida, para ejecutarse en el navegador con ONNX Runtime Web. El script compara las salidas de ONNX Runtime y de PyTorch en 16 imágenes de validación: diferencia máxima de 4,7 × 10⁻⁶ y las mismas predicciones. El archivo ocupa 16,8 MB.

No se aplicó cuantización (reducir los pesos de 32 a 8 bits): el modelo ya cabe en un teléfono y responde en unos 150 ms en un navegador de escritorio, y la cuantización añadiría una pérdida de exactitud sin una necesidad que la justifique.
