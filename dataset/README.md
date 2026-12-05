# Dataset de instrumental dental

Imágenes propias de ocho instrumentos de odontología, obtenidas como fotogramas de videos grabados por el autor. Los videos originales (40 archivos, 1,47 GB) no se incluyen en el repositorio por su tamaño. Los fotogramas se regeneran a partir de ellos con los scripts de `scripts/`.

## Instrumentos

| Código | Instrumento | Uso en el proyecto |
|---|---|---|
| obj01 | Tallador de Hollenback n.º 3 | Clase de la aplicación |
| obj02 | Espátula para cera n.º 7 (Lecron) | Clase de la aplicación |
| obj03 | Espátula para resina compuesta (titanio dorado) | Clase de la aplicación |
| obj04 | Pinza perforadora de dique de goma (Ainsworth) | Clase de la aplicación |
| obj05 | Pinza portagrapas (Palmer / Brewer) | Objeto desconocido: calibración del umbral (validación) y rechazo (prueba) |
| obj06 | Fórceps de extracción n.º 150 | Clase de la aplicación |
| obj07 | Arco de Young (arco metálico portadique) | Objeto desconocido: solo prueba |
| obj08 | Explorador dental n.º 23 (hoz) | Objeto desconocido: solo prueba |

## Protocolo de captura

### Equipo y lugar

- Dispositivo: teléfono Honor X7c, cámara trasera en modo automático (exposición, enfoque y balance de blancos automáticos).
- Formato: video MP4, 1920 × 1080 píxeles, 30 fotogramas por segundo, unos 30 s por video.
- Lugar: sala de un departamento, la misma para todas las sesiones.
- Fecha: un solo día, entre las 14:30 y las 17:30 aproximadamente.

### Sesiones

Cada sesión combina una iluminación y un fondo distintos. Cada una alimenta una sola partición, de modo que ningún video ni ninguna condición se comparte entre entrenamiento, validación y prueba.

| Sesión | Partición | Iluminación | Fondo | Objetos | Hora de grabación |
|---|---|---|---|---|---|
| A | Entrenamiento | Cálida (artificial) | Cartulina negra | obj01–obj06 | 14:33–14:39 y 15:44–15:50 |
| B | Prueba | Natural | Cartulina blanca | obj01–obj06 | 14:41–14:48 y 15:30–15:41 |
| B | Prueba | Natural | Cartulina blanca | obj07, obj08 | 17:24–17:28 |
| C | Validación | Combinada (cálida + natural) | Tela azul (taburete tapizado) | obj01–obj06 | 17:09–17:21 |

Las horas provienen del metadato `creation_time` de cada video, convertido a hora local (UTC−4).

### Procedimiento

- Se graban dos videos por objeto y sesión:
  - `plano`: el instrumento descansa sobre el fondo y la cámara gira a su alrededor.
  - `vert`: el instrumento se apoya de lado o inclinado contra un rollo de papel de cocina, que sirve de soporte.
- La cámara se sostiene a mano a unos 30–40 cm del instrumento. La distancia varía a lo largo del video por el movimiento de la mano.
- Cada video recorre unos 180° alrededor del instrumento (media vuelta).
- El teléfono se sostiene en vertical u horizontal según el video. La orientación queda guardada en el metadato de rotación y se aplica al extraer los fotogramas.

### Convención de nombres

```
objNN_{train|val|test}_{condición}_{plano|vert}_vN.mp4
objNN_{train|val|test}_{condición}_{plano|vert}_vN_fNNNN.jpg   (fotogramas)
```

- `condición`: `cal-negro` (sesión A), `nat-blanco` (sesión B) o `comb-azul` (sesión C).
- Todo en minúsculas, sin espacios ni acentos. El código `objNN` une los videos, las etiquetas y las fichas de `products/products.json`.

## Archivo `labels.csv`

Una fila por video. Se genera con:

```
python scripts/create_labels.py --videos-dir <carpeta de los videos>
```

| Columna | Origen | Descripción |
|---|---|---|
| `video` | nombre | Nombre del video sin extensión. |
| `code`, `split`, `condition`, `orientation`, `take` | nombre | Código del objeto, partición (`train`, `val`, `test`), condición de la sesión, tipo de toma (`plano`, `vert`) y número de toma. |
| `product`, `in_app` | `products/products.json` | Nombre del instrumento y si es una clase de la aplicación. Vacío y `False` para obj07 y obj08, que no tienen ficha. |
| `width`, `height`, `rotation` | ffprobe | Resolución codificada y rotación guardada por el teléfono. |
| `frame_width`, `frame_height` | calculado | Tamaño de los fotogramas una vez aplicada la rotación. |
| `duration_s`, `fps`, `creation_time_utc` | ffprobe | Duración, fotogramas por segundo y hora de grabación (UTC). |
| `support_visible`, `background_objects` | revisión manual | `si`/`no`. El script conserva estos valores al volver a ejecutarse. |

### Revisión manual

Cada video se revisó con cinco fotogramas repartidos a lo largo de su duración.

- `support_visible`: `si` si el rollo de papel aparece en algún fotograma.
- `background_objects`: `si` si aparece algún objeto distinto del instrumento, el soporte y el fondo de la sesión (muebles, mochila, calzado). Los fragmentos de piso visibles en el borde del fondo no se cuentan.

Resultado: el soporte y los muebles aparecen en los 20 videos `vert` y en ningún video `plano`. Como cada clase tiene los mismos tipos de toma, estos elementos no distinguen una clase de otra. Tres videos `plano` muestran un objeto en el borde: `obj04_train_cal-negro_plano_v1` (calzado), `obj05_val_comb-azul_plano_v1` y `obj06_val_comb-azul_plano_v1` (mochila).

Los videos de obj05 de la sesión A (`train`) existen, pero no se usan para entrenar: obj05 se reserva como objeto desconocido.

## Extracción de fotogramas

```
python scripts/extract_frames.py --videos-dir <carpeta de los videos>
```

- **Tasa: 1 fotograma por segundo.** En un segundo la cámara gira lo suficiente para que dos fotogramas seguidos muestren el instrumento desde un ángulo distinto. Con tasas mayores se obtendrían muchas imágenes casi idénticas, que aumentan el número de muestras sin aportar información nueva. Cada video de unos 30 s produce entre 30 y 32 fotogramas, y cada clase reúne unos 60 por partición.
- **Tamaño: lado corto de 512 píxeles**, con la relación de aspecto original. Conserva el detalle necesario para la entrada del modelo (224 píxeles) y ocupa unos 46 MB en total.
- **Orientación:** ffmpeg aplica la rotación guardada en cada video, de modo que todos los fotogramas quedan derechos. Hay fotogramas verticales (512 × 910) y horizontales (910 × 512).
- **Salida:** `data/frames/{split}/{code}/{video}_fNNNN.jpg`. Esta carpeta no se incluye en el repositorio; se regenera con el script.
- **Objetos desconocidos:** los videos de obj05 de la sesión A no se extraen, para que el modelo no vea nunca este objeto durante el entrenamiento.

## División y conteo

```
python scripts/check_dataset.py
```

El script comprueba que no haya fuga de datos entre particiones y escribe `dataset/counts.csv`. Termina con error si alguna comprobación falla:

1. Cada fotograma pertenece a un video de `labels.csv` y está en la carpeta de su partición y su código.
2. Los fotogramas de un mismo video están en una sola partición.
3. Cada condición de captura (sesión) alimenta una sola partición.
4. Ningún objeto desconocido aparece en entrenamiento.
5. Ninguna imagen idéntica (mismo hash MD5) aparece en dos particiones.
6. Cada clase de la aplicación tiene al menos 30 fotogramas en cada partición.

Para comprobar que el script detecta errores, se copió un fotograma de entrenamiento a prueba y uno de obj05 a entrenamiento. Las comprobaciones 1, 2, 4 y 5 reportaron ambos casos.

| Código | Instrumento | En la app | Entrenamiento | Validación | Prueba | Total |
|---|---|---|---:|---:|---:|---:|
| obj01 | Tallador de Hollenback n.º 3 | Sí | 61 | 62 | 60 | 183 |
| obj02 | Espátula para cera n.º 7 | Sí | 60 | 60 | 60 | 180 |
| obj03 | Espátula para resina compuesta | Sí | 61 | 61 | 61 | 183 |
| obj04 | Pinza perforadora de dique | Sí | 60 | 60 | 60 | 180 |
| obj05 | Pinza portagrapas | No | 0 | 61 | 61 | 122 |
| obj06 | Fórceps de extracción n.º 150 | Sí | 60 | 60 | 61 | 181 |
| obj07 | Arco de Young | No | 0 | 0 | 61 | 61 |
| obj08 | Explorador n.º 23 | No | 0 | 0 | 61 | 61 |
| **Total** | | | **302** | **364** | **485** | **1151** |

Las cinco clases de la aplicación están equilibradas: entre 60 y 62 imágenes por partición.

## Aumento de datos

El aumento de datos se aplica solo a las imágenes de entrenamiento, al vuelo en cada época: no se guardan imágenes nuevas y el modelo ve una variante distinta de cada fotograma en cada pasada. Validación y prueba se usan sin modificar, porque deben representar fotografías reales.

Cada transformación responde a una diferencia concreta entre el entrenamiento y las condiciones de uso:

| Transformación | Parámetros | Diferencia que compensa |
|---|---|---|
| Cambio de color (`ColorJitter`) | brillo 0,4 · contraste 0,4 · saturación 0,3 · tono 0,05 | El entrenamiento solo tiene luz cálida; validación, prueba y la aplicación tienen luz natural o combinada. La cámara automática varía además la exposición. |
| Escala de grises (`RandomGrayscale`) | p = 0,2 | Reduce la dependencia de la dominante cálida y del color de las cintas, y obliga al modelo a apoyarse en la forma. |
| Recorte aleatorio (`RandomResizedCrop`) | 224 px, área 70–100 % | Distancia variable al grabar a mano y encuadre distinto en la aplicación. El mínimo de 70 % evita recortes que dejen fuera los instrumentos pequeños de las tomas `plano`. |
| Espejo horizontal (`RandomHorizontalFlip`) | p = 0,5 | Cada video cubre unos 180°: la imagen espejo aproxima la mitad no grabada. |
| Rotación (`RandomRotation`) | ±15° | Inclinación del teléfono al sostenerlo a mano. |
| Desenfoque (`GaussianBlur`) | p = 0,2, núcleo de 5 px | Fotografías movidas o desenfocadas. |

No se aplican:

- **Espejo vertical:** un instrumento invertido no es una vista que el usuario fotografíe.
- **Mezcla de imágenes (Mixup, CutMix):** complejidad adicional sin una diferencia del dataset que la justifique.
- **Sustitución del fondo:** exigiría segmentar el instrumento. El fondo negro del entrenamiento queda como limitación.

## Limitaciones conocidas

1. **Luz y fondo cambian a la vez entre sesiones.** No se puede separar el efecto de la iluminación del efecto del fondo.
2. **Entrenamiento con una sola condición.** Todas las imágenes de entrenamiento tienen luz cálida y fondo negro. El aumento de datos busca compensarlo en parte.
3. **Cobertura de 180°.** Cada instrumento se ve solo desde una mitad.
4. **Cámara en automático.** La exposición y el balance de blancos varían dentro de un mismo video.
5. **Soporte visible.** El rollo de papel aparece en todos los videos `vert`, de todas las clases y sesiones, y es más grande que los instrumentos.
6. **Fondo de la habitación.** En los videos `vert` se ven muebles y el piso de la sala, igual en todas las sesiones.
7. **Cintas de color.** Varios instrumentos llevan una cinta de identificación: amarilla en obj01 y obj06; rosada en obj03, obj05 y obj07; roja en obj08. El modelo podría usar el color de la cinta como pista.
8. **Fotogramas correlacionados.** Los fotogramas de un mismo video son muy parecidos entre sí. Por eso la división se hace por video y sesión, nunca por fotograma.
9. **Horario distinto para obj07 y obj08.** Sus videos de prueba se grabaron unas dos horas después que el resto de la sesión B, con una luz natural distinta.
10. **Un solo ejemplar por instrumento.** El modelo aprende ese ejemplar concreto; otros fabricantes pueden tener diferencias de forma o acabado.

## Privacidad

Los videos no muestran personas. En el fondo de algunos videos aparecen muebles y objetos de la sala donde se grabó.

Los videos y los fotogramas extraídos no se publican en el repositorio (`data/` está excluida en `.gitignore`); solo se publican las etiquetas, los conteos y las figuras de resultados.

Las capturas de la prueba en el teléfono (`results/phone/screenshots/`) muestran, en dos casos, una mano sobre el instrumento, sin rostros ni otros rasgos que identifiquen a la persona. Ninguna conserva metadatos EXIF ni ubicación GPS.

La aplicación procesa la foto dentro del navegador: la imagen no se envía ni se guarda en ningún servidor.
