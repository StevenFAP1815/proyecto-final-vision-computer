# Base de fichas de productos

`products.json` guarda la ficha de cada instrumento. La aplicación la consulta con el código que devuelve el modelo y muestra los campos descriptivos al usuario.

## Estructura

```json
{
  "schema_version": "1.0",
  "environment": "Odontología",
  "products": [ { "code": "obj01", "name": "...", "...": "..." } ]
}
```

| Campo | Tipo | Se muestra en la app | Descripción |
|---|---|---|---|
| `code` | texto | No | Identificador único (`obj01` … `obj06`). Coincide con la etiqueta del modelo y con el prefijo de las imágenes del dataset. |
| `name` | texto | Sí | Nombre del instrumento. |
| `category` | texto | Sí | Área clínica o de laboratorio a la que pertenece. |
| `usage` | texto | Sí | Para qué sirve el instrumento. |
| `material` | texto | Sí | Material de fabricación. |
| `sterilization` | texto | Sí | Método y condiciones de esterilización. |
| `precautions` | texto | Sí | Usos incorrectos y riesgos que se deben evitar. |
| `maintenance` | texto | Sí | Limpieza y cuidado después del uso. |
| `in_app` | booleano | No | `true` si el instrumento es una clase que la aplicación reconoce; `false` si se reserva como objeto desconocido. |
| `sources` | lista de textos | No | Referencias (formato APA) de los catálogos, registros y manuales de los que proviene la información. |

## Instrumentos

| Código | Instrumento | En la app |
|---|---|---|
| obj01 | Tallador de Hollenback n.º 3 | Sí |
| obj02 | Espátula para cera n.º 7 (Lecron) | Sí |
| obj03 | Espátula para resina compuesta (titanio dorado) | Sí |
| obj04 | Pinza perforadora de dique de goma (Ainsworth) | Sí |
| obj05 | Pinza portagrapas (Palmer / Brewer) | No: objeto desconocido |
| obj06 | Fórceps de extracción n.º 150 | Sí |

## Fuentes de la información

Los datos de identificación y uso provienen de catálogos y registros de fabricantes. Los datos de esterilización y mantenimiento se apoyan en el manual de reprocesamiento de instrumental manual de Hu-Friedy, que cubre:

- esterilización por vapor a 121 °C (30 min) o a 132–134 °C (4 min);
- lubricación de los instrumentos articulados antes de esterilizar;
- prohibición de cepillos metálicos, lana de acero y agentes halogenados, ácidos o alcalinos fuertes.

Para la pinza perforadora se usan además las instrucciones de uso de un perforador de dique estilo Ainsworth. Prohíben la desinfección química y la esterilización en frío.

Las referencias completas de cada instrumento están en el campo `sources` de `products.json`.

Los catálogos corresponden a modelos comerciales del mismo tipo de instrumento, no necesariamente al ejemplar fotografiado.
