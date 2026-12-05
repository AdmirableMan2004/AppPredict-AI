# AppPredict AI v3.0 — Revisión de la Fase 2

Universidad de Huánuco · Fundamentos de Ciencia de Datos · Ing. Fabio Rodríguez.

**Estado: infraestructura de experimentación revisada y probada; entrenamiento definitivo pendiente.**
No se ha sustituido ningún modelo activo, modificado la aplicación ni publicado cambios en GitHub.

## 1. Archivos revisados y límites de la revisión

Se revisaron los scripts Python de `app/`, las plantillas, ambos notebooks (código y salidas guardadas), los dos CSV y el script `entrenar_v3.py`. Se contrastaron el PPT de avance y los textos extraíbles de los siete materiales del curso. Las láminas que contienen solo capturas no aportan código verificable mediante esa extracción. No se ejecutaron las rutas web ni operaciones con usuarios reales.

Fuente del proyecto: `AppPredict-AI .zip`. No es una copia Git con historial verificable: no permite comprobar el commit local `22a8f7c`, `requirements-lock.txt` ni la rama de tu PC. La consulta web del repositorio no permitió obtener su contenido. El informe se refiere al ZIP disponible y al estado local que describiste; los comandos de instalación incluyen comprobar la rama.

Las dos copias guardadas de `entrenar_v3.py` tienen exactamente los mismos bytes:

`SHA-256 f1c9b70a059e441ef6dcb627e590774cd8d8a8808279ee2d44cb1a24a892c8a9`.

## 2. Hallazgos verificados

| Hallazgo | Evidencia en el proyecto | Conclusión y tratamiento |
|---|---|---|
| R² de regresión bajo | `notebooks/02_modelos.ipynb`, celda 3: MAE 0.3783, RMSE 0.5433, R² 0.0415 | Salida histórica guardada, coherente con la referencia que proporcionaste. Todavía no demuestra mejoras v3. Un R² bajo implica poca variación de rating explicada; no significa «4.15 % de precisión». |
| Clasificación moderada | Notebook 02, celda 4: Accuracy 58.13 %, F1 Weighted 0.5413 | Evaluación histórica. Se añade F1 Macro como criterio para dar el mismo peso a cada clase. |
| Imputación antes de dividir | `notebooks/01_eda_y_limpieza.ipynb`, celda 4: mediana de tamaño por categoría y global usando todas las filas | Fuga en el preprocesamiento. La versión revisada aprende medianas e imputación categórica dentro del pipeline de cada fold. La imputación v3 usa mediana global del fold, no la mediana por categoría v2; se documenta esa diferencia. |
| Selección mediante prueba | Notebook 02, celdas 3 y 4: ordena resultados del 20 % y elige ganador | El 20 % histórico dejó de ser una prueba independiente. En v3 no decide el ganador; se conserva solo como diagnóstico. |
| Etiquetas desordenadas | Notebook 02, celda 5: `target_names=labels` sin `labels=labels` | Scikit-learn ordena las clases de texto: Alta, Baja, Media. La lista de nombres se pasó como Baja, Media, Alta. Las métricas globales no cambian, pero sí la interpretación de cada fila. |
| PDF sin autorización por propietario | `app/main.py`, ruta `/descargar-reporte/{prediction_id}` | Busca solo el ID; no obtiene al usuario ni filtra por propietario. Confirmado mediante inspección, pendiente de corrección funcional en Fase 5. El historial sí filtra por usuario. |
| Clave de sesión incrustada | `app/main.py`, configuración de `SessionMiddleware` | Confirmado. Pendiente mover a configuración de entorno y revisar las sesiones en Fase 5. |
| Validaciones insuficientes | `procesar_prediccion()` acepta cadenas y flotantes de formulario sin verificar opciones, rangos ni finitud; registro sin validación suficiente en servidor | Los atributos HTML no sustituyen validación del servidor. Pendiente Fases 4/5. |
| Tamaños fuera de distribución | `app/templates/analizar.html`: permite hasta 1000 MB; CSV observado llega a 100 MB | Confirmado. También se ofrecen Android 9 y 10 aunque los valores observados llegan a 8.0. Se exportan rangos del dataset; todavía no se cambia el formulario. |
| Interpretación de confianza | `app/main.py`: máximo de `predict_proba` × 100; plantilla muestra «Confianza de la IA» | Es una probabilidad asignada por el clasificador sin calibración verificada. No es exactitud global, intervalo de confianza ni probabilidad de éxito comercial. Pendiente adecuar la web y el PDF. |
| README ausente | No existe en el ZIP | Confirmado para esta copia. README general pendiente Fase 6; se incluyen instrucciones específicas de experimentación ahora. |
| Recomendaciones por reglas | `app/recommender.py`: umbrales fijos de precio, tamaño y Android | No son efectos causales aprendidos. No deben presentarse como mejoras garantizadas por el modelo. Revisión pendiente Fase 4. |

Correspondencia correcta de las filas **del reporte histórico guardado**:

| Nombre mostrado en v2 | Clase realmente evaluada | Soporte guardado |
|---|---|---:|
| Baja | Alta | 780 |
| Media | Baja | 630 |
| Alta | Media | 522 |

No se ha reescrito ese notebook: se conserva como evidencia histórica. El script nuevo pasa explícitamente el mismo orden a la matriz y al reporte.

## 3. Auditoría del dataset de 2018

| Etapa | Registros |
|---|---:|
| CSV original | 10,841 |
| Fila con rating fuera de 1–5 eliminada | 1 |
| Duplicados por nombre de aplicación eliminados después | 1,181 |
| Aplicaciones depuradas para clasificación | 9,659 |
| Aplicaciones con rating válido para regresión | 8,196 |
| Regresión: entrenamiento / diagnóstico histórico | 6,556 / 1,640 |
| Clasificación: entrenamiento / diagnóstico histórico | 7,727 / 1,932 |

Se verificaron exactamente los nombres y objetivos de las particiones frente al CSV limpio y a `train_test_split(random_state=42)`, con estratificación para clasificación. No basta con usar la misma semilla: también coinciden orden, filtrado y objetivos.

Los 1,227 tamaños desconocidos y 992 valores de Android desconocidos permanecen como nulos hasta el ajuste de cada pipeline. No se imputa Rating: las 1,463 filas sin ese objetivo no se usan para regresión y sí pueden usarse para clasificación.

Se conservan los umbrales de v2, sin calcularlos a partir del dataset:

- Baja: menos de 10,000 instalaciones.
- Media: desde 10,000 hasta 100,000, inclusive.
- Alta: más de 100,000.

`Installs` representa los umbrales de instalaciones informados en el CSV, no necesariamente el número exacto de descargas. No se usa como predictor, ni se usan Reviews, Rating, App o variables posteriores al lanzamiento para predecir popularidad.

Se mantiene la conversión v2 de tamaño y Android para facilitar la comparación: k/1024, redondeo a dos decimales, y 4.0.3 → 4.0. Esto no es un análisis semántico de versiones. Un esquema moderno debe tratar Android con otra representación y se evaluará como experimento separado.

La deduplicación usa `App` y primera aparición. Al no tener identificador de paquete, puede confundir aplicaciones diferentes con el mismo nombre; no es posible resolverlo completamente con este CSV. No se elige la fila con más instalaciones o mejores valoraciones.

## 4. Qué estaba bien y qué faltaba en el script anterior

El script anterior ya separaba 80/20 antes de ajustar los pipelines, hacía CV de cinco folds en entrenamiento, elegía por MAE y F1 Macro, fijaba el orden de clases y exportaba candidatos fuera de `models/`.

Faltaban búsqueda de hiperparámetros, RMSE/R² en CV, métricas por fold, manifiestos de particiones, hashes de datos/código, importancias, gráficos de confusión, protección de ejecuciones anteriores y estimación mediante selección anidada. El diagnóstico del 20 % se etiquetaba correctamente como histórico, pero no coincidía con una evaluación independiente.

## 5. Implementación entregada

Se reutilizan `preparar_datos`, el pipeline, los algoritmos y las funciones de evaluación del script anterior. Las cuatro entregas son:

| Ruta relativa al repositorio | Propósito |
|---|---|
| `entrenar_v3.py` | Script revisado. Sustituye el anterior si lo habías copiado. |
| `tests/test_entrenar_v3.py` | Pruebas automáticas de limpieza, fuga, particiones, búsqueda y serialización. |
| `docs/FASE2_REVISION.md` | Este diagnóstico y decisiones científicas. |
| `docs/FASE2_EJECUCION.md` | Instalación, comandos y lectura de salidas en Windows. |

Algoritmos implementados ahora:

- Regresión: referencias media/mediana, Ridge, Gradient Boosting con configuración v2 ajustada de nuevo, Gradient Boosting con pérdida absoluta, Random Forest, Extra Trees e HistGradientBoosting.
- Clasificación: referencia mayoritaria, regresión logística, árbol, Gradient Boosting con configuración v2 ajustada de nuevo, Random Forest, Extra Trees e HistGradientBoosting.

La configuración de Gradient Boosting de v2 se mantiene fija como referencia. Los otros modelos reciben variantes de hiperparámetros. Se incluyen opciones de pesos equilibrados y sin equilibrar para clasificación, según la familia.

La búsqueda usa `GridSearchCV` sobre configuraciones predefinidas y variantes muestreadas con `ParameterSampler`, semilla 42. Con el presupuesto predeterminado son 18 configuraciones de regresión y 17 de clasificación, evaluadas en los mismos cinco folds por tarea: 175 ajustes de CV más reajustes de ganadores y referencias. El presupuesto es pequeño deliberadamente; no es optimización exhaustiva ni Bayesiana. Las familias tienen espacios y costos distintos.

**CatBoost y XGBoost todavía no están implementados ni evaluados**. No estaban instalados en el entorno de verificación. Se mantienen como siguiente ampliación de la Fase 2: requieren dependencias, compatibilidad, codificación de clases en XGBoost, pruebas de serialización y fijar su presupuesto antes de evaluar. El script no los omite silenciosamente ni inventa sus métricas.

## 6. Cómo se separan las evaluaciones

| Resultado | Uso permitido | Límite |
|---|---|---|
| Salidas v2 y referencias que aportaste | Antecedente histórico | No son nuevas mediciones v3. |
| Mejor puntuación de CV no anidada | Elegir algoritmo y parámetros dentro del 80 % | Puede ser optimista por selección; no debe venderse como rendimiento final. |
| CV anidada opcional, 5 externas × 5 internas | Estimar el procedimiento completo de selección dentro del 80 % | Es validación interna histórica, con variabilidad de particiones; no demuestra rendimiento en 2026. |
| Diagnóstico del 20 % conocido de v2 | Comparación contextual con datos ya examinados | No prueba independiente. No se usa para cambiar la selección. |
| Dataset externo futuro | Evaluación separada después de congelar protocolo | Aún no disponible ni evaluado. Exige comprobar identidad de apps, fechas, esquema y ausencia de solapamientos. |

En CV anidada se repite la búsqueda de todas las familias en cada entrenamiento externo. No se elige primero una familia con todo el 80 % para después llamar «anidada» a la evaluación de esa familia. El modelo candidato final se ajusta en el 80 % con la búsqueda completa; las métricas externas describen el procedimiento, no exactamente ese único ajuste.

Una nueva división aleatoria del mismo CSV no elimina el conocimiento adquirido en v2. Una CV anidada reduce el sesgo de selección del experimento nuevo, pero no borra decisiones anteriores basadas en todo el dataset.

Las regresiones se evalúan con recorte a [1,5], igual que la aplicación actual; el joblib conserva el pipeline y la aplicación seguirá necesitando aplicar `np.clip` al predecir. El clasificador conserva clases de texto compatibles con el uso actual de `classes_`. No se integran automáticamente estos candidatos en FastAPI.

Las importancias por permutación se calculan sobre el holdout histórico, con cinco repeticiones y las siete variables originales. Son descriptivas, pueden verse afectadas por la correlación entre Category y Genres y entre Type y Price, y no expresan causalidad. No se usan para seleccionar variables. Su SD es variabilidad entre permutaciones, no intervalo de confianza.

## 7. Evaluación de otra fuente de datos

Se verificó la fuente primaria de Gautham Prakash: [Google-Playstore-Dataset](https://github.com/gauthamp10/Google-Playstore-Dataset) y su ficha [Kaggle](https://www.kaggle.com/datasets/gauthamp10/google-playstore-apps). El autor declara 2.3 millones de apps, 24 atributos y recolección en junio de 2021. Es posterior a 2018; no es un dataset actual de 2026.

No se descargó el CSV completo ni se comprobó aún su esquema real, limpieza, licencia específica de la descarga, categorías o solapamiento de apps. La licencia del repositorio no sustituye comprobar la del archivo utilizado. No se mezcló con los datos existentes. Una fecha reciente de publicación de una copia no prueba que la recolección sea reciente.

Antes de incorporarlo:

1. Verificar fecha de recolección y procedencia del CSV concreto; registrar hash y licencia.
2. Identificar apps por paquete cuando exista y auditar duplicados y solapamientos con los datos históricos.
3. Revisar disponibilidad de las siete entradas; comprobar especialmente Genres. No inventar esa variable ni obtenerla del resultado.
4. Revisar tamaño, moneda, Android, rating 0/sin valoraciones y significado de instalaciones.
5. Decidir si se conserva el esquema de siete entradas o se evalúa un modelo nuevo con entradas comunes. Registrar la decisión antes de medir.
6. Reservar una evaluación que no se utilice para selección; si se cambia un modelo tras verla, ese conjunto deja de ser prueba final.
7. Si se usa una muestra por los 8 GB de RAM, fijar el muestreo y documentar la población a la que aplican sus resultados. No equilibrar artificialmente la evaluación.

El problema sigue siendo estimar asociaciones con apps ya publicadas. Una instantánea no permite demostrar el éxito de apps inéditas a 30/90 días: falta un horizonte de seguimiento común, además de marketing, calidad y antigüedad de cada app.

## 8. Pruebas y pendientes

Se realizaron las comprobaciones técnicas descritas en `docs/FASE2_EJECUCION.md`. Las métricas de pruebas rápidas o datos sintéticos no se presentan como mejoras del modelo.

Las funcionalidades web, usuarios, historial y diseño oscuro/azul permanecen en los archivos originales. Las vulnerabilidades identificadas siguen pendientes en el servidor v2 y deben tratarse en su fase, antes de una publicación pública.

**Fase 2 permanece abierta:** faltan el entrenamiento completo en el entorno del usuario, valorar su resultado frente a referencias, ampliar CatBoost/XGBoost si procede, decidir la nueva fuente y resolver la evaluación externa. No corresponde un commit de «Fase 2 completada» todavía.

## 9. Coherencia con la exposición y el curso

El PDF de Clase 3 distingue aprendizaje supervisado, regresión y clasificación. Los materiales de clases 4 y 5–6 conectan analítica descriptiva, predictiva y prescriptiva con decisiones y calidad de datos. El protocolo revisado separa esos niveles: los gráficos describen, los modelos estiman y las reglas solo orientan.

El PPT guardado dice «Curso: Inteligencia Artificial», propone Random Forest y contiene cifras ilustrativas de interfaz. Según tu instrucción actual, en Fase 6 se deberá actualizar el curso a «Fundamentos de Ciencia de Datos», el docente, integrantes y modelos realmente seleccionados. Los ejemplos 81/82 % no son métricas experimentales y no deben reutilizarse como resultados finales. No se cambia el PPT en esta entrega.

Referencias metodológicas primarias: [evitar fuga con pipelines](https://scikit-learn.org/stable/common_pitfalls.html) y [validación anidada](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html). La documentación explica por qué el preprocesamiento debe aprender solo de entrenamiento y por qué seleccionar y evaluar con la misma CV puede producir optimismo.
