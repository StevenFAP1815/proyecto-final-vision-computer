# Aplicación web

Aplicación de una sola página (HTML, CSS y JavaScript, sin compilación). El reconocimiento se ejecuta en el propio navegador con ONNX Runtime Web: la foto no sale del dispositivo y no hace falta un servidor con el modelo.

## Arquitectura

```mermaid
flowchart LR
    subgraph Cliente["Cliente: navegador del teléfono o del computador"]
        UI["Interfaz<br/>index.html · app.js"]
        PRE["Preprocesamiento<br/>relleno a cuadrado · 224 px · normalización"]
        RT["ONNX Runtime Web<br/>(WebAssembly)"]
    end
    subgraph Servidor["Servidor de archivos estáticos (GitHub Pages)"]
        M["Modelo<br/>models/model.onnx"]
        C["Configuración<br/>models/model_config.json<br/>clases · umbral · normalización"]
        DB["Base de fichas<br/>products/products.json"]
    end
    UI -- "foto" --> PRE --> RT
    RT -- "probabilidades" --> UI
    M -. "se descarga al abrir" .-> RT
    C -. "se descarga al abrir" .-> UI
    DB -. "se descarga al abrir" .-> UI
```

- **Cliente:** captura la foto, la preprocesa, ejecuta el modelo y muestra el resultado.
- **Modelo:** MobileNetV3-Large ajustado a las cinco clases y exportado a ONNX (ver `models/README.md`).
- **Base de datos:** `products/products.json`, consultada con el código que devuelve el modelo.

El servidor solo sirve archivos. El modelo, la configuración y las fichas se descargan una vez al abrir la página; después, cada reconocimiento ocurre en el dispositivo.

## Flujo

```mermaid
flowchart TD
    A["Cámara activa"] --> B["Tomar foto o subir imagen"]
    B --> C["Preprocesamiento y modelo"]
    C --> D{"¿Confianza ≥ umbral?"}
    D -- "Sí" --> E["Ficha del instrumento<br/>y confianza"]
    D -- "No" --> F["«Producto no reconocido»<br/>y confianza"]
    E --> G["Escanear otro producto"]
    F --> G
    G --> A
```

## Pantallas

1. **Captura:** vista de la cámara trasera, botón «Tomar foto» y opción «Subir imagen».
2. **Resultado:**
   - Si la confianza alcanza el umbral: nombre, categoría, uso, material, esterilización, precauciones, mantenimiento y fuentes del instrumento.
   - Si no lo alcanza: el aviso «Producto no reconocido» y una invitación a tomar otra foto, en lugar de una ficha que podría ser equivocada.
   - En ambos casos: la confianza en porcentaje, una barra con la marca del umbral y el tiempo de análisis en milisegundos.
   - Botón «Escanear otro producto», que limpia el resultado y vuelve a la cámara.

## Preprocesamiento

`app.js` repite el preprocesamiento de inferencia de `src/data.py` con los valores de `models/model_config.json`:

1. Rellenar la imagen hasta un cuadrado con el color medio de ImageNet, sin recortar.
2. Redimensionar a 224 × 224 píxeles.
3. Escalar a [0, 1] y normalizar con la media y la desviación estándar de ImageNet.

El redimensionado del navegador y el de Python usan filtros de interpolación ligeramente distintos. Para una misma imagen de validación, la diferencia media entre ambos tensores fue de 0,009 unidades normalizadas (menos de un nivel de gris sobre 255). Aun así, en imágenes con un fondo distinto al del entrenamiento la confianza puede cambiar de forma apreciable con diferencias tan pequeñas (por ejemplo, 50 % en Python frente a 76 % en el navegador para un fotograma de obj06): el modelo es poco estable fuera de las condiciones de entrenamiento.

## Ejecución local

La cámara del navegador solo funciona en una página segura (HTTPS) o en `localhost`. Desde la raíz del repositorio:

```
python -m http.server 8000
```

y abrir `http://localhost:8000/app/`.

## Dependencia externa

ONNX Runtime Web 1.20.1 se carga desde la CDN jsDelivr (`cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1`), con la versión fijada.
