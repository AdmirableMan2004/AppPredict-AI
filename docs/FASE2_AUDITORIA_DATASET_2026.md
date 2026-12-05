# AppPredict AI — Auditoría del dataset candidato de 2026

Universidad de Huánuco · Fundamentos de Ciencia de Datos · Ing. Fabio Rodríguez.

**Decisión: adecuado para un experimento paralelo con seis entradas; incompatible como reemplazo directo del modelo de siete entradas de 2018.** Su procedencia reciente no garantiza una mejora predictiva. Todavía no se ha entrenado ningún modelo con este dataset.

## 1. Qué contiene el ZIP recibido

Fuente recibida: `archive (1)(1).zip`, descargada de la ficha [Google Play Store App Dataset 2026](https://www.kaggle.com/datasets/abhijitdalal26/google-play-store-app-dataset-2026). El proyecto del autor es [play-store-app-analysis](https://github.com/abhijitdalal26/play-store-app-analysis). La ficha de Kaggle fue localizada, pero no devolvió metadatos legibles suficientes para confirmar la licencia; el ZIP tampoco incluye un archivo de licencia. Se conserva la procedencia y quedan pendientes esos metadatos antes de redistribuir datos.

| Archivo | Filas | Columnas | Unidad de observación |
|---|---:|---:|---|
| apps.csv | 11,176 | 46 | Una aplicación por app_id |
| app_country_stats.csv | 111,307 | 12 | Aplicación/país/fecha de captura |
| discovery_signals.csv | 75,812 | 10 | Señal de descubrimiento |

La integridad del ZIP fue comprobada. Los hashes de los tres CSV se registran en `docs/AUDITORIA_DATASET_2026.json`; no se incluyen los datos originales en este paquete de código.

Las fechas `scraped_at` de apps van del **5 de mayo al 4 de junio de 2026**, verificadas directamente en los archivos y convertidas a UTC. Son fechas de observación, no fechas de lanzamiento: el dataset contiene apps observadas en 2026, no exclusivamente apps creadas ese año.

Los diez mercados observados son US, IN, BR, ID, MX, GB, DE, JP, KR y PH. Perú no está incluido. Seleccionar moneda USD no demuestra que una observación corresponda al mercado estadounidense.

## 2. Compatibilidad con las entradas originales

| Entrada actual | Campo nuevo | Resultado de la revisión |
|---|---|---|
| Category | genre_id | Disponible, 48 códigos; taxonomía distinta de 2018, especialmente en juegos. |
| Genres | genre / categories | No son una reproducción del Genres compuesto de 2018. No se fuerza una equivalencia. |
| Content Rating | content_rating | Disponible; nueve etiquetas y varios sistemas de clasificación regional. |
| Type | free | Disponible; se convierte a Free/Paid tras validar. |
| Price | price + currency | Disponible; hay varias monedas y valores ausentes. |
| Size_MB | size | **11,176 nulos: 100 % ausente.** |
| Min_Android_Ver | android_version, android_version_text, required_android_version | **100 % ausentes en las tres columnas.** |

No se rellena tamaño o Android con 0 ni con una mediana de 2018 para aparentar compatibilidad. Tampoco se copian valores antiguos mediante coincidencias de título. El script `entrenar_v3.py` de 2018 y sus modelos siguen usando sus siete entradas; no deben recibir los CSV nuevos de seis entradas.

El perfil paralelo propuesto usa información que un desarrollador puede planificar antes del lanzamiento:

| Entrada del perfil 2026 | Campo de origen | Tipo |
|---|---|---|
| Category | genre_id | Categórica |
| Content Rating | content_rating | Categórica |
| Type | free | Categórica: Free/Paid |
| Price | price, restringido a USD | Numérica |
| Ad_Supported | contains_ads | Binaria 0/1 |
| In_App_Purchases | in_app_purchases | Binaria 0/1 |

Se prefiere genre_id a genre porque este último tiene 47 nombres para 48 códigos: el nombre Sports corresponde a más de un código. Los códigos evitan fusionar esas categorías por accidente. `ad_supported` y `contains_ads` coinciden en este archivo; solo se usa uno para evitar duplicar la misma información.

`description` y `summary` permitirían investigar texto, pero no se añaden automáticamente: describen el producto observado en la tienda, que puede diferir de una propuesta previa al lanzamiento. El perfil de seis entradas mantiene el experimento interpretable y acotado.

## 3. Objetivos y reglas de preparación

En apps.csv completo:

- 2,245 ratings ausentes.
- 1,021 ratings iguales a cero.
- 7,910 ratings observados entre 1 y 5, todos con conteo positivo de valoraciones.
- Los ratings cero no son una calificación válida en nuestra escala de 1 a 5: se tratan como objetivo ausente, sin imputarlos.

Se fija una cohorte **currency=USD**, sin convertir monedas con tasas actuales ni mezclar precios regionales. Se excluyen 104 apps: 72 INR, una GBP y 31 sin moneda. Estas últimas también tienen precio ausente y free=False; no se interpretan como apps de pago a precio cero.

Con esa regla, el conjunto preparado contiene:

| Concepto | Registros |
|---|---:|
| Apps únicas en la cohorte USD | 11,072 |
| Regresión: rating válido y conteo de valoraciones positivo | 7,870 |
| Sin objetivo válido de rating, conservadas para clasificación | 3,202 |
| Clasificación con instalaciones válidas | 11,072 |
| Baja: menos de 10,000 instalaciones | 2,267 |
| Media: de 10,000 a 100,000 inclusive | 3,046 |
| Alta: más de 100,000 | 5,759 |

En la cohorte USD hay 2,191 ratings ausentes y 1,011 ceros. Las seis entradas no tienen nulos en esta cohorte. No se calcula ninguna mediana, escalado, vocabulario ni selección estadística de entradas durante la preparación. Cualquier transformación aprendida futura debe seguir dentro del pipeline de cada fold.

Los umbrales de popularidad son los mismos del proyecto original y se calculan a partir de `min_installs`, comprobando su coincidencia con el tramo público `installs`. No se sustituye el objetivo por `max_installs` ni se usan instalaciones, ratings o reviews como predictores. Los límites de los tramos no representan necesariamente el número exacto de descargas.

## 4. Identidad, tablas regionales y posibles fugas

apps.csv tiene 11,176 app_id únicos, pero 489 repeticiones adicionales de título. Por eso se conserva la identidad por paquete: no se eliminan apps distintas solo por compartir título.

app_country_stats.csv presenta:

- 11,173 app_id distintos; tres apps de la tabla base carecen de observaciones regionales.
- Ninguna app regional sin correspondencia en la tabla base.
- Cero repeticiones de la clave app_id/país/fecha, pero diez observaciones adicionales al considerar solo app_id/país, por diferentes capturas.
- 8,679 apps con ratings distintos entre sus observaciones regionales.
- Precios regionales sin una columna de moneda en esa tabla.

No se unen estas filas para convertir 11 mil apps en 111 mil observaciones aparentemente independientes. Separarlas aleatoriamente podría colocar la misma app en entrenamiento y validación. Tampoco se suman instalaciones de países: esos valores pueden reflejar un contador global de la tienda y no descargas exclusivamente regionales.

`discovery_signals.csv` contiene 11,193 app_id distintos, de los cuales 17 no tienen fila base. Sus fuentes son search, chart_page y archive. No se usa chart_rank, el método de descubrimiento, el keyword de búsqueda o el contador de señales como entrada de predicción: son propiedades de la recolección y algunas reflejan popularidad ya observada.

Hay 248 coincidencias exactas entre títulos nuevos y nombres del CSV histórico de 2018. Esto no prueba por sí solo identidad de paquetes, pero impide asumir que todo el conjunto representa apps nunca vistas. El CSV de 2018 no tiene app_id para verificar completamente ese solapamiento. Una fecha reciente no convierte automáticamente al dataset en prueba independiente del proyecto anterior.

## 5. Límites científicos que se conservan

La cohorte USD tiene media de rating 4.2902, mediana 4.4243 y solo 261 apps calificadas de 1 a 3 entre las 7,870 con objetivo válido. Los ratings continúan concentrados en la parte alta; no hay evidencia todavía de que el R² vaya a mejorar.

La recolección se apoya en búsquedas, rankings y archivos; no es una muestra aleatoria demostrada de todo Google Play. Puede sobrerrepresentar apps visibles. El modelo describirá esta población observada y no debe anunciarse como un retrato completo del mercado peruano.

Sigue faltando un horizonte uniforme de seguimiento desde el lanzamiento. Predecir instalaciones acumuladas de apps ya publicadas no demuestra que una app inédita alcanzará cierta popularidad a 30 o 90 días. No se añaden variables posteriores al lanzamiento para subir las cifras.

Un experimento de seis entradas en una población diferente no se compara directamente con las métricas de siete entradas de 2018 para atribuir una mejora al dataset. Las comparaciones válidas requerirán referencias en las mismas particiones y distinguir efectos de población, fecha, entradas y algoritmo.

## 6. Implementación de esta entrega

Se añaden, sin reemplazar los scripts ni modelos anteriores:

- `preparar_2026.py`: auditoría relacional y preparación determinista de la cohorte USD.
- `tests/test_preparar_2026.py`: seis pruebas de objetivos, identidad, monedas, umbrales, booleanos y ausencia de variables inventadas.
- `docs/FASE2_AUDITORIA_DATASET_2026.md`: este informe.
- `docs/AUDITORIA_DATASET_2026.json`: perfil y hashes calculados sobre el archivo recibido.
- `docs/diccionario_entradas_2026.csv`: correspondencia exacta de entradas.

El preparador genera una carpeta única en `experiments/v3_2026/preparacion_FECHA_ID/`, con:

- `apps_preparadas.csv`: cohorte con ambos objetivos y los ausentes de Rating conservados.
- `regresion.csv`: solo filas con rating válido.
- `clasificacion.csv`: filas para popularidad.
- `preparacion.json`: identidad de fuentes/código, entradas, reglas y auditoría.

No entrena modelos ni exporta joblib. No copia datos sobre `dataset/googleplaystore.csv`, no modifica FastAPI, usuarios, interfaz o modelos activos y no realiza acciones Git. Los campos técnicos de identidad y fecha se conservan para trazabilidad, sin incluirse como predictores.

## 7. Pasos en tu PC

1. Copia el contenido del paquete de código dentro de `C:\Users\PC\Desktop\AppPredict-AI`.
2. Descomprime el ZIP descargado de Kaggle y coloca sus tres CSV directamente en:

   `C:\Users\PC\Desktop\AppPredict-AI\dataset\2026_original\`

   Deben quedar `apps.csv`, `app_country_stats.csv` y `discovery_signals.csv`, sin una carpeta extra entre ellos y `2026_original`.
3. Con venv activado y en `feature/v3-mejoras`, ejecuta:

```powershell
python -m unittest discover -s .\tests -p test_preparar_2026.py -v
python .\preparar_2026.py --source .\dataset\2026_original
```

Deben pasar seis pruebas y aparecer 11,176 apps originales, cohorte USD de 11,072, regresión de 7,870 y clasificación de 11,072. Las seis entradas son diferentes de las del experimento anterior. Los 12 tests del entrenamiento 2018 siguen siendo una suite distinta: no se sobrescriben.

## 8. Validación realizada y siguiente trabajo

Se verificó la integridad del ZIP, se inspeccionaron las columnas de los tres archivos y se ejecutó el preparador con los CSV reales. Se comprobaron filas, unicidad de App_ID, nulos de entradas y conteos por objetivo/clase. Pasaron las seis pruebas automáticas del preparador en el entorno de revisión. Deben repetirse en tu Windows, cuyas versiones de pandas y NumPy son distintas.

El siguiente paso es adaptar el motor de experimentación para aceptar explícitamente este perfil de seis entradas, reutilizando los algoritmos y la metodología existentes. Se definirán las particiones por App_ID, los modelos de referencia y las reglas de evaluación antes de entrenar. CatBoost y XGBoost siguen pendientes de incorporación y verificación; no se afirma que ya estén entrenados ni que vayan a superar las referencias.

Este conjunto constituye un experimento paralelo. La decisión de integrarlo en la web se tomará después de evaluar su utilidad y de adaptar el formulario para mostrar con claridad cuáles entradas usa cada versión. La Fase 2 sigue abierta.
