# Resultados

Todos los resultados de esta carpeta se obtienen con el conjunto de **prueba** (sesión B: luz natural, fondo blanco), que no se usó para entrenar, elegir la época ni fijar el umbral. El umbral de confianza (0,82) se fijó antes con el conjunto de validación.

| Carpeta | Script | Contenido |
|---|---|---|
| `training/` | `scripts/train.py` | Curvas de pérdida y exactitud por época, resumen del entrenamiento. |
| `threshold/` | `scripts/calibrate_threshold.py` | Barrido y gráfica del umbral en validación. |
| `test/` | `scripts/evaluate.py` | Métricas, predicciones y matrices de confusión en prueba. |
| `baseline/` | `scripts/baseline_embeddings.py` | Línea base sin entrenamiento. |
| `latency/` | `scripts/latency.py` y prueba en navegador | Tiempo de respuesta. |
| `robustness/` | `scripts/robustness.py` | Exactitud ante cambios simulados de luz, ángulo y oclusión. |
| `errors/` | `scripts/error_analysis.py` | Errores por clase y toma, ejemplos y mapas Grad-CAM. |
| `phone/` | Prueba manual en el teléfono | Resultados de la aplicación publicada con los instrumentos físicos y capturas representativas. |

## 1. Clasificación de las cinco clases (302 imágenes)

| Métrica | Sin umbral | Con umbral 0,82 (lo que muestra la app) |
|---|---:|---:|
| Exactitud | **78,5 %** | 41,7 % |
| F1 macro | **0,785** | 0,528 |
| Imágenes aceptadas | 100 % | 42,4 % |
| Exactitud entre las aceptadas | 78,5 % | **98,4 %** |

Con umbral, una imagen rechazada («no reconocido») cuenta como error.

Lectura: el umbral convierte a la aplicación en un sistema prudente. Cuando muestra una ficha acierta en el 98 % de los casos, pero rechaza más de la mitad de las fotos de instrumentos que sí conoce.

Matrices de confusión: `test/confusion_closed.png` (sin umbral) y `test/confusion_threshold.png` (con umbral, incluye los objetos desconocidos y la columna «no reconocido»).

Por clase (sin umbral):

| Clase | Precisión | Sensibilidad | F1 |
|---|---:|---:|---:|
| obj01 · Tallador de Hollenback | 0,77 | 0,55 | 0,64 |
| obj02 · Espátula para cera | 0,61 | 0,72 | 0,66 |
| obj03 · Espátula para resina | 0,70 | 0,92 | 0,79 |
| obj04 · Perforadora de dique | 1,00 | 0,87 | 0,93 |
| obj06 · Fórceps n.º 150 | 0,93 | 0,87 | 0,90 |

Las dos pinzas articuladas (obj04, obj06) se reconocen bien. Los tres instrumentos de mano delgados (obj01, obj02, obj03) concentran 49 de los 65 errores: es el grupo de clases parecidas previsto al elegir los productos.

## 2. Rechazo de objetos desconocidos (umbral 0,82)

| Objeto | Imágenes | Rechazadas | Aceptadas como |
|---|---:|---:|---|
| obj05 · Pinza portagrapas | 61 | 18,0 % | obj04 (50) |
| obj07 · Arco de Young | 61 | 49,2 % | obj02 (21), obj04 (9), obj01 (1) |
| obj08 · Explorador n.º 23 | 61 | 72,1 % | obj02 (17) |
| **Total** | **183** | **46,4 %** | |

En validación, el mismo umbral rechazaba el 85 % de obj05; en prueba rechaza el 18 %. Con luz natural y fondo blanco, el modelo asigna a la pinza portagrapas confianzas altas como perforadora de dique (89–99 %), su instrumento más parecido. El umbral calibrado en una sesión no se trasladó a otra: la confianza de la softmax no es una medida fiable de «objeto desconocido» fuera de las condiciones de calibración.

Cada desconocido aceptado se confunde con un instrumento de forma parecida: obj05 con la otra pinza de aislamiento, obj08 (delgado) con la espátula delgada obj02.

## 3. Comparación con una línea base

Línea base sin entrenamiento: la misma red MobileNetV3-Large con sus pesos de ImageNet, sin ajuste, como extractor de embeddings. Cada clase se representa por el promedio de los embeddings de sus imágenes de entrenamiento, y cada imagen nueva recibe la clase más parecida por similitud coseno. Su umbral se calibra en validación con el mismo criterio.

| Prueba | Línea base (embeddings + coseno) | Modelo ajustado |
|---|---:|---:|
| Exactitud sin umbral | 62,6 % | **78,5 %** |
| F1 macro sin umbral | 0,629 | **0,785** |
| Exactitud con umbral | 17,6 % | **41,7 %** |
| Rechazo de desconocidos | **55,2 %** | 46,4 % |

El ajuste fino eleva la exactitud de 62,6 % a 78,5 %. La línea base rechaza algo más de desconocidos, pero porque acepta muy pocas imágenes en general (27 % de las conocidas).

## 4. Tiempo de respuesta

Preprocesamiento más inferencia de una foto, sin contar la carga inicial:

| Dispositivo | Entorno | Mediana | Percentil 95 |
|---|---|---:|---:|
| Portátil Intel i5-1135G7 | Python + ONNX Runtime 1.32 | 10,5 ms | 11,7 ms |
| Portátil Intel i5-1135G7 | Chrome + ONNX Runtime Web 1.20.1 | 52 ms | 65 ms |
| Teléfono Honor X7c | Chrome + ONNX Runtime Web 1.20.1 | 215 ms | máximo 245 ms |

La primera inferencia en el navegador tarda unos 90–340 ms. En el teléfono, el tiempo se toma del valor que muestra la aplicación en 16 análisis (sección 7).

## 5. Robustez ante cambios simulados

Cada condición se aplica a las 302 imágenes de prueba de las cinco clases (semilla fija).

| Condición | Exactitud sin umbral | Aceptadas y correctas (umbral 0,82) |
|---|---:|---:|
| Original | 78,5 % | 41,7 % |
| Luz más oscura (×0,5) | 78,8 % | 43,1 % |
| Luz más brillante (×1,5) | 80,1 % | 42,4 % |
| Rotación 30° | 67,5 % | 33,8 % |
| Rotación 60° | 58,9 % | 23,2 % |
| Oclusión del 25 % del área | 47,4 % | 9,6 % |
| Oclusión del 50 % del área | 24,2 % | 0,0 % |

Los cambios de brillo apenas afectan, coherente con el aumento de datos de color. Las rotaciones grandes reducen la exactitud: el entrenamiento solo incluye ±15°. La oclusión es lo que más afecta: los instrumentos son delgados y un rectángulo puede taparlos casi por completo.

## 6. Análisis de errores

Exactitud sin umbral por clase y tipo de toma (`errors/accuracy_by_class_orientation.csv`):

| Clase | `plano` | `vert` |
|---|---:|---:|
| obj01 | 66,7 % | 43,3 % |
| obj02 | 66,7 % | 76,7 % |
| obj03 | 100 % | 83,9 % |
| obj04 | 93,3 % | 80,0 % |
| obj06 | 96,8 % | 76,7 % |
| **Total** | **84,8 %** | **72,2 %** |

Errores más frecuentes (`errors/top_confusions.csv`): obj01 → obj02 (19), obj02 → obj03 (9), obj01 → obj03 (8), obj02 → obj01 (8), obj06 → obj03 (7).

Grad-CAM (`errors/gradcam_*.png`):

- **Aciertos:** el mapa se concentra sobre el instrumento.
- **Errores:** en varias tomas `vert` el mapa se reparte entre el instrumento, la base del rollo de papel y los muebles del fondo. Las tomas `vert` tienen más elementos ajenos y el instrumento ocupa menos superficie.
- **Desconocidos aceptados:** el modelo mira el objeto, no el fondo, pero lo asocia a la clase de forma más parecida.
- **Cintas de color:** la hipótesis de que el modelo usara el color de la cinta no se confirma en estos casos. obj05 tiene cinta rosada como obj03, y se confunde con obj04, la pinza sin cinta.

`errors/errors_examples.png` muestra ocho errores representativos.

## 7. Prueba con los instrumentos físicos en el teléfono

La aplicación publicada se usó desde un teléfono Honor X7c (Chrome), con los ocho instrumentos físicos, luz cálida de interior y fondos que no aparecen en los videos: pared clara, superficie gris, tela, en la mano y sobre la pierna. Se tomaron 29 capturas de pantalla. Algunas muestran solo la parte inferior de la ficha (confianza y tiempo, sin la foto) y dos pares corresponden al mismo análisis. `phone/phone_tests.csv` registra cada captura, su instrumento real y el uso que se le dio. `phone/screenshots/` guarda seis capturas representativas.

**Instrumentos de la aplicación** (9 fotos con el instrumento visible):

| Resultado | Fotos | Detalle |
|---|---:|---|
| Ficha correcta | 6 | obj01, obj04 (2), obj06 (3), incluido el fórceps tapado en parte por una mano y sostenido en la mano en otra habitación |
| Ficha incorrecta | 2 | obj03 → fórceps (obj06); fórceps tapado casi por completo → perforadora (obj04) |
| «No reconocido» | 1 | obj02 (63,4 %; la clase más probable era la correcta) |

Las capturas que muestran solo la ficha dan confianzas de 90,0–99,9 % en las fichas aceptadas.

**Objetos desconocidos** (la respuesta correcta es «Producto no reconocido»):

| Objeto | Fotos | Rechazadas | Aceptadas como |
|---|---:|---:|---|
| obj05 · Pinza portagrapas | 1 | 0 | obj04 |
| obj07 · Arco de Young | 5 | **5** (39–63 %) | — |
| obj08 · Explorador n.º 23 | 2 | 1 (55,7 %) | obj02 |
| **Total** | **8** | **6** | |

**Tiempo de análisis en el teléfono** (16 análisis distintos): mediana 215 ms, mínimo 201 ms, máximo 245 ms.

**Lectura.** Con fondos y lugares nuevos, la aplicación identifica las dos pinzas grandes (obj04, obj06) y rechaza el arco de Young en todas las fotos. Los fallos repiten los patrones de la sección 2:

- **Desconocidos parecidos a una clase.** La pinza portagrapas se acepta como perforadora y el explorador como espátula para cera. Ambos comparten la silueta de la clase con que se confunden (pinza articulada; mango delgado y recto con una punta curva). El modelo solo aprendió a separar las cinco clases entre sí: para él, cualquier imagen pertenece a una de ellas, y la softmax reparte la probabilidad solo entre esas cinco. Un objeto nuevo que se parece mucho a una clase recibe una confianza alta y supera el umbral. El arco de Young, con una forma de «U» distinta a todas, sí recibe confianzas bajas y se rechaza.
- **Oclusión fuerte.** Con la mano tapando casi todo el fórceps, la ficha mostrada es incorrecta, coherente con la caída de exactitud ante oclusión de la sección 5.
- **Instrumentos delgados.** El único rechazo y uno de los dos errores ocurren entre obj02 y obj03, el grupo de clases parecidas.

Es una muestra pequeña y no planificada: confirma los patrones de las pruebas con el conjunto de prueba, pero no sustituye sus cifras.
