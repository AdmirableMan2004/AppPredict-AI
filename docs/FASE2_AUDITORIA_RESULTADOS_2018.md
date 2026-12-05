# AppPredict AI — Auditoría del primer entrenamiento v3 y siguiente experimento

Universidad de Huánuco · Fundamentos de Ciencia de Datos · Ing. Fabio Rodríguez.

**Conclusión:** la ejecución recibida es coherente. El clasificador es un candidato válido para continuar evaluando; el rating mejora MAE pero presenta sobreestimación fuerte de las apps con rating bajo. La Fase 2 continúa abierta y no se integran todavía los candidatos en FastAPI.

## 1. Ejecución auditada

- Archivo recibido: `Resultados_v3_anidado.zip`, 59 archivos.
- Ejecución: `completo_20261205T002323Z_7d1fba47`.
- Estado del manifiesto: `completado`; duración: 1,418.78 segundos, aproximadamente 23 min 39 s.
- Entorno registrado: Python 3.12.10, scikit-learn 1.9.1, pandas 3.1.2, NumPy 2.5.5 y joblib 1.6.0.
- Dataset: 10,841 filas originales; 9,659 depuradas; 8,196 con rating válido.
- Entrenamiento: 6,556 apps para regresión y 7,727 para clasificación; holdouts históricos: 1,640 y 1,932.
- Validación anidada: cinco folds externos y cinco internos, semilla 42; selección por MAE y F1 Macro.

Se verificaron **260 condiciones de consistencia**, registradas en `docs/resultados_v3_2018/auditoria.json`:

1. Integridad del ZIP y estado de finalización.
2. Hashes exactos del CSV y del script usado, contrastado con el paquete anterior `AppPredict_AI_v3_Correccion_F1.zip`.
3. Hashes de los dos joblib originales y de las opciones del formulario: coinciden con el proyecto v2 disponible.
4. Separación de entrenamiento y holdout, cobertura de filas y ausencia de nombres App compartidos entre ellos.
5. Separación de todos los folds internos respecto a la validación externa; cobertura de cada fila exactamente una vez por nivel de validación.
6. Correspondencia de objetivos e índices de predicción con el CSV original.
7. Recálculo de MAE, RMSE, R², Accuracy y F1 de las predicciones externas; medias y SD por fold.
8. Recálculo de todas las métricas históricas, incluido LogLoss con sus probabilidades por clase.
9. Coincidencia de la matriz, reporte y promedios/SD de las 12 búsquedas (seis por tarea).
10. Elección de ganadores conforme a los criterios declarados y probabilidades históricas válidas que suman uno.

`advertencias.txt` está vacío. No se recibió el log completo de la terminal: esto no certifica la ausencia de mensajes de trabajadores que no quedaran capturados allí. Las probabilidades externas no se exportaron en esta primera versión; por eso no se pudo recalcular su LogLoss por fila. Sí se verificó su promedio/SD a partir del CSV de folds.

No se cargaron los joblib v3 en el entorno de auditoría, cuyas versiones de librerías difieren. La comprobación de guardado/recarga registrada por el script ocurrió en tu propio entorno; la auditoría independiente aquí valida las predicciones y metadatos exportados, no reproduce los ajustes ni carga los estimadores.

## 2. Comparaciones que deben mantenerse separadas

### 2.1. Evaluación histórica de los candidatos

| Regresión | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| v2 original, salida histórica previa | 0.3783 | 0.5433 | 0.0415 |
| GB configuración v2, reajustado con pipeline v3 | 0.378971 | 0.544099 | 0.038561 |
| HistGradientBoosting seleccionado por MAE | **0.368288** | 0.555172 | −0.000970 |
| Referencia media | 0.390093 | 0.555391 | −0.001758 |
| Referencia mediana | 0.382073 | 0.573628 | −0.068626 |

| Clasificación | Accuracy ↑ | F1 Weighted ↑ | F1 Macro ↑ |
|---|---:|---:|---:|
| v2 original, salida histórica previa | 58.13 % | 0.5413 | 0.5109 |
| GB configuración v2, reajustado con pipeline v3 | 59.16 % | 0.561156 | 0.533119 |
| HistGradientBoosting seleccionado por F1 Macro | **59.73 %** | **0.599773** | **0.582158** |
| Referencia mayoritaria | 40.37 % | 0.232232 | 0.191740 |

La referencia reajustada NO es el joblib v2 original: conserva sus hiperparámetros, pero aprende con la imputación nueva. Esta comparación permite distinguir los antecedentes v2 de una referencia con el mismo pipeline del experimento actual. No se atribuye toda diferencia al algoritmo.

En el holdout histórico, HistGradientBoosting mejora el F1 Macro del GB reajustado aproximadamente 0.0490; Accuracy sube unos 0.57 puntos porcentuales. Frente al resultado original previo, las diferencias son aproximadamente 0.0713 y 1.60 puntos, respectivamente. Este holdout ya se utilizó en v2 y no es una prueba independiente.

### 2.2. Evaluación interna anidada del procedimiento de selección

| Tarea y métrica | Media | SD entre folds |
|---|---:|---:|
| Regresión: MAE | 0.357358 | 0.004850 |
| Regresión: RMSE | 0.533247 | 0.009839 |
| Regresión: R² | −0.006351 | 0.008781 |
| Clasificación: Accuracy | 56.36 % | 1.57 puntos porcentuales |
| Clasificación: F1 Weighted | 0.562923 | 0.013026 |
| Clasificación: F1 Macro | 0.543106 | 0.012440 |
| Clasificación: LogLoss | 0.925258 | 0.024617 |

Estos valores pertenecen al procedimiento que vuelve a seleccionar algoritmo y parámetros en cada fold externo. En regresión ganaron HistGradientBoosting en cuatro folds y Gradient Boosting MAE en uno. En clasificación ganaron Extra Trees en dos, Random Forest en uno e HistGradientBoosting en dos. Por tanto, no son las métricas externas de un único HistGradientBoosting fijo.

No se comparan directamente estas cifras con el holdout v2 para afirmar mejoras. La SD entre cinco folds no es un intervalo de confianza ni prueba de significación estadística. La selección del modelo final siguió la CV interna del 80 %, no estas puntuaciones externas ni el 20 % histórico.

Se calcularon referencias adicionales sin nuevos entrenamientos de ML: para cada fold externo se obtiene la media/mediana/clase mayoritaria exclusivamente de su entrenamiento externo y se evalúa sobre las mismas filas externas.

| Referencia externa, medias por fold | MAE | RMSE | R² |
|---|---:|---:|---:|
| Constante media | 0.378110 | **0.531720** | −0.000411 |
| Constante mediana | 0.365512 | 0.545522 | −0.053078 |
| Procedimiento v3 seleccionado por MAE | **0.357358** | 0.533247 | −0.006351 |

El procedimiento reduce MAE unos 0.00815 puntos frente a la mediana, aproximadamente 2.23 %. Su RMSE es ligeramente peor que la constante media en estos mismos folds. No corresponde describir al rating como superior en todas las métricas.

La referencia mayoritaria externa obtiene Accuracy 40.38 %, F1 Weighted 0.232284 y F1 Macro 0.191758. Los CSV de referencias por fold y sus medias están incluidos en el paquete.

## 3. Qué falla en regresión

Las predicciones externas varían poco: aproximadamente de 3.66 a 4.76 estrellas, con desviación de 0.098, mientras el rating real tiene desviación de 0.532. En particular:

| Rating real, predicciones externas | Apps | Rating real medio | Rating predicho medio | MAE |
|---|---:|---:|---:|---:|
| De 1 a 3 | 278 | 2.508 | 4.258 | **1.750** |
| Mayor de 3 hasta 4 | 1,640 | 3.729 | 4.251 | 0.522 |
| Mayor de 4 hasta 5 | 4,638 | 4.437 | 4.287 | 0.216 |

Las 278 apps con rating ≤3 son aproximadamente el 4.24 % de las filas externas y acumulan cerca del 49.89 % del error cuadrático total. El MAE global pequeño oculta este problema en la cola de calificaciones bajas. El desglose es exploratorio, posterior al entrenamiento; no es un nuevo conjunto de prueba ni un objetivo de selección independiente.

![Rating real y predicho por rango](resultados_v3_2018/rating_por_rango_oof.png)

La pérdida `absolute_error` favorece un ajuste de tipo mediana. Es coherente que reduzca MAE sin mejorar RMSE. Esto no demuestra que la pérdida sea la única causa: la información de las siete entradas, el desequilibrio de ratings y las limitaciones del dataset también pueden influir.

Un R² negativo significa un desempeño peor, bajo error cuadrático, que usar la media de los objetivos del conjunto evaluado. R² no es «porcentaje de precisión». La comparación práctica con una referencia entrenable se realiza arriba, ajustando su constante solo en entrenamiento.

No se eliminan las apps de rating bajo ni se agregan Reviews/Installs como predictores del rating para subir las métricas: no son información disponible antes del lanzamiento.

## 4. Dificultad por clase de popularidad

Reporte agregado de las predicciones externas de los cinco folds:

| Clase | Apps | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baja | 2,517 | 0.5559 | 0.6087 | 0.5811 |
| Media | 2,090 | 0.3815 | **0.3641** | **0.3726** |
| Alta | 3,120 | 0.6929 | 0.6609 | 0.6765 |

De las 2,090 apps Media, 761 se clasificaron correctamente, 768 como Baja y 561 como Alta. La clase intermedia sigue siendo la más difícil. No se cambian sus umbrales después de ver estos resultados para mejorar artificialmente el reporte.

![Matriz de clasificación externa](resultados_v3_2018/matriz_oof.png)

Este reporte concatena las predicciones externas y las evalúa juntas. Por eso su F1 Macro agregado (0.543388) difiere ligeramente de la media de F1 Macro por fold (0.543106). Son dos agregaciones válidas distintas; el resumen principal conserva la media por fold del protocolo. Lo mismo aplica a RMSE/R² y F1 Weighted agregados.

## 5. Importancias y probabilidades

En el holdout histórico, las mayores importancias por permutación son Category, Size_MB y Min_Android_Ver en regresión, y Category, Size_MB, Min_Android_Ver y Price en clasificación.

- En rating se expresa aumento de MAE al permutar; en clasificación, caída de F1 Macro. Las magnitudes no se comparan entre tareas ni se convierten en porcentajes de causalidad.
- Se calcularon sobre un holdout conocido, con cinco permutaciones; son descriptivas.
- Type y Price contienen información relacionada; Category y Genres también. Una importancia individual pequeña no basta para retirar una entrada.
- Los porcentajes de `predict_proba` no están calibrados ni representan probabilidad de éxito comercial. El menor LogLoss histórico de HistGradientBoosting (0.873055) frente al GB reajustado (0.874312) es una diferencia pequeña y no demuestra calibración.

## 6. Ajuste implementado para el siguiente experimento

Se reutiliza el mismo script y se añaden dos candidatos de regresión:

- `HistGradientBoosting MSE`: misma familia, con pérdida `squared_error`.
- `Gradient Boosting MSE`: variante con pérdida `squared_error` y búsqueda de parámetros; la configuración v2 fija continúa separada como referencia.

Se conservan los candidatos MAE, las siete entradas, la limpieza, las semillas, las particiones, la selección por MAE y los reportes de RMSE/R². No se cambia el criterio para elegir el modelo que dé un R² más vistoso después de examinar el holdout.

Con tres configuraciones por familia hay 24 configuraciones de regresión frente a las 18 anteriores. Se comparan las funciones de pérdida como una ampliación exploratoria motivada por el primer resultado; no se presenta como un protocolo completamente ajeno a los datos ya examinados. No hay resultados nuevos de este ajuste en el dataset real y no se promete que mejore R² o MAE.

Se añade `--task regresion` para ejecutar solo esa tarea y conservar el resultado previo de clasificación. Cada ejecución sigue creando una carpeta única dentro de `experiments/v3/` y no reemplaza la corrida auditada ni los modelos activos.

**CatBoost, XGBoost, otra fuente de datos, calibración y evaluación externa continúan pendientes.** No se incorporan silenciosamente paquetes nuevos ni se afirma haber evaluado esos algoritmos. El dataset de 2018 y su limitada información de prelanzamiento siguen condicionando el alcance de todos los resultados.

## 7. Archivos y comandos en tu PC

Copia el contenido de este ZIP dentro de `C:\Users\PC\Desktop\AppPredict-AI` conservando la estructura. Se reemplazan solo:

- `entrenar_v3.py`
- `tests\test_entrenar_v3.py`

Se añaden este informe y `docs\resultados_v3_2018\`, que contienen datos de auditoría y gráficos. No se modifican `app/`, `models/`, los CSV originales, la base de usuarios ni los notebooks.

Con tu venv activado y la rama `feature/v3-mejoras`, comprueba:

```powershell
python -m unittest discover -s .\tests -p test_entrenar_v3.py -v
python .\entrenar_v3.py --quick --task regresion --jobs 2
```

Ahora son **12 pruebas**: se añade una prueba que ejecuta la interfaz de comandos y comprueba que seleccionar regresión no entrena ni exporta clasificación. Se probaron las variantes nuevas y el flujo anidado completo sobre 90 filas sintéticas. Las métricas sintéticas no se usan como resultados del proyecto. La combinación exacta de tus versiones de Windows debe verificarse con esos comandos.

Si las pruebas y el modo rápido terminan correctamente, ejecuta el experimento nuevo solo para regresión:

```powershell
python .\entrenar_v3.py --nested --task regresion --jobs 2 2>&1 | Tee-Object -FilePath .\entrenamiento_v3_regresion_perdidas.log
```

Se mantienen cinco folds externos y cinco internos. No hace falta volver a entrenar clasificación ahora. Conserva la nueva carpeta y comparte `metricas.json`, `comparacion_regresion.csv`, `busqueda_regresion.csv`, `anidada_regresion_folds.csv`, `anidada_regresion_resumen.json` y `advertencias.txt`.

En este subexperimento, el JSON contiene solo la tarea solicitada. El informe anterior sigue documentando la corrida inicial de ambas tareas; su número de configuraciones y sus once pruebas corresponden a aquella versión, mientras que este documento explica la ampliación actual.

No se hace commit de «Fase 2 completada» ni push todavía. La integración web depende de revisar el conjunto de resultados y de conservar las limitaciones en la interfaz, el informe y la exposición.

## 8. Referencias metodológicas

- [HistGradientBoostingRegressor: funciones de pérdida](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).
- [Interpretación de R²](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html).
- [Elección de métricas y objetivos de predicción](https://scikit-learn.org/stable/modules/model_evaluation.html).

Las mediciones de este documento proceden del ZIP recibido y de recálculos sobre sus predicciones; las referencias explican su interpretación y no aportan cifras del proyecto.
