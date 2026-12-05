# AppPredict AI — Revisión de selección 2026 y ampliación de boosting

Universidad de Huánuco · Fundamentos de Ciencia de Datos · Ing. Fabio Rodríguez.

## 1. Revisión de la selección recibida

Archivo recibido: `Resultados_seleccion_2026.zip`. Ejecución: `seleccion_20261205T032745Z_43f1f75c`.

La ejecución consta como `seleccionado_sin_evaluar_holdout`. Duró aproximadamente 64.85 segundos. Se verificaron integridad del ZIP, las medias y desviaciones de todas las configuraciones a partir de sus cinco folds, la elección de cada ganador según el criterio declarado y los hashes de los dos joblib exportados. Las particiones de CV cubren una vez cada fila de desarrollo correspondiente a la tarea y no contienen App_ID de la reserva. El archivo de advertencias capturadas está vacío; no se recibió el log completo de trabajadores.

No se cargaron los joblib recibidos con versiones diferentes ni se repitió la evaluación con datos reservados. La auditoría valida consistencia de archivos y cálculos exportados, no reproduce el entrenamiento completo. No hay predicciones por fila en este ZIP, por lo que no corresponde afirmar que se recalcularon errores desde predicciones como en la auditoría anidada de 2018.

### Regresión: CV de selección

| Modelo | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Gradient Boosting MAE | **0.347810** | 0.518600 | −0.009706 |
| HistGradientBoosting, pérdida absoluta | 0.347906 | 0.518687 | −0.010002 |
| Constante mediana | 0.360752 | 0.533066 | −0.066786 |
| GB con parámetros v2, reajustado en 2026 | 0.362407 | 0.501829 | 0.054530 |
| HistGradientBoosting MSE | 0.363130 | 0.501185 | 0.056986 |
| Constante media | 0.377125 | 0.516192 | −0.000353 |

La selección por MAE es coherente. El ganador reduce el error absoluto frente a la mediana, pero tiene RMSE ligeramente peor que la constante media. Su R² continúa cercano a cero y negativo. La diferencia de MAE entre los dos primeros modelos es aproximadamente 0.000096, pequeña frente a la variación entre folds; no se presenta como superioridad estadísticamente demostrada.

Los resultados MSE muestran de nuevo un intercambio entre métricas. No se cambia el criterio para favorecer el R² después de ver estas cifras. Estos son resultados de desarrollo utilizados para seleccionar y pueden ser optimistas.

### Clasificación: CV de selección

| Modelo | Accuracy | F1 Weighted | F1 Macro |
|---|---:|---:|---:|
| Extra Trees | 50.59 % | 0.514874 | **0.471535** |
| HistGradientBoosting | 49.99 % | 0.509516 | 0.467733 |
| Random Forest | 50.53 % | 0.512625 | 0.467278 |
| GB con parámetros v2, reajustado en 2026 | **55.61 %** | 0.515270 | 0.441850 |
| Clase mayoritaria | 52.02 % | 0.355964 | 0.228114 |

Extra Trees gana según F1 Macro, que da el mismo peso a las tres clases, aunque su Accuracy es menor que la referencia mayoritaria. No corresponde afirmar que ganó en todas las métricas ni llamar a 0.471535 «47.15 % de exactitud» o «confianza». El resultado es moderado y necesita análisis por clase cuando se generen predicciones de evaluación.

Se mantienen seis entradas, 8,857 apps de desarrollo, 6,301 con rating observado en desarrollo, y 2,215 apps en reserva. Los resultados no se comparan directamente con las métricas de siete entradas y otra población de 2018.

## 2. Ampliación implementada

El indicador nuevo `--boosting-extra` añade:

- CatBoost MAE y CatBoost MSE para regresión.
- XGBoost MAE y XGBoost MSE para regresión.
- CatBoost y XGBoost para clasificación, con pesos equilibrados o sin ellos en el espacio de búsqueda.

Los modelos anteriores siguen participando en la selección completa. Se mantienen MAE y F1 Macro como criterios, las mismas seis entradas, la semilla, la división por App_ID y los cinco folds. La reserva no se utiliza para entrenar, elegir, calibrar o medir esta ampliación.

`modelos_boosting.py` implementa adaptadores compatibles con sklearn. Cada clasificador ajusta su LabelEncoder dentro de su propio fit, recupera las etiquetas originales Alta/Baja/Media y devuelve probabilidades alineadas con `classes_`. Los pesos de clase se calculan exclusivamente con el objetivo de entrenamiento de cada fold. Esto evita enviar textos directamente al XGBClassifier y mantiene el orden correcto de las probabilidades.

Las dos familias usan inicialmente el mismo pipeline OneHot/escala que los demás modelos. **Esta comparación no explota el tratamiento categórico nativo de CatBoost**; esa sería otra variante, no una capacidad que pueda darse por evaluada aquí. No se calculan codificaciones con objetivos fuera de los folds.

La pérdida de entrenamiento absoluta/cuadrática no cambia el criterio de selección, que sigue siendo MAE. En XGBoost se usan `reg:absoluteerror` y `reg:squarederror`; en CatBoost, MAE y RMSE. Las probabilidades de clasificación siguen sin calibración verificada.

Se usa CPU, un hilo interno por ajuste, y uno o dos procesos de CV. CatBoost tiene `allow_writing_files=False`, evitando que ajustes paralelos escriban archivos auxiliares en un directorio compartido. No se aplica early stopping contra el holdout ni se ajustan umbrales utilizando sus etiquetas.

## 3. Presupuesto

Con `--boosting-extra` y tres configuraciones por familia:

| Tarea | Configuraciones antes | Configuraciones con ampliación |
|---|---:|---:|
| Regresión | 24 | 36 |
| Clasificación | 17 | 23 |

La selección normal evalúa 59 configuraciones × cinco folds = 295 ajustes de CV, más el reajuste del ganador por tarea. Cada familia conserva una configuración inicial y recibe hasta dos variantes muestreadas con semilla 42. No es una optimización exhaustiva ni una comparación del máximo potencial de cada algoritmo.

La opción `--nested` sigue disponible; con estas familias y cinco por cinco más la selección final implica 1,770 ajustes de CV, además de los reajustes de cada búsqueda. No se necesita ejecutar ambos modos para una misma etapa. La siguiente comparación propuesta es la normal, manteniendo intacta la reserva final.

La prueba rápida con la ampliación solo ejecuta cuatro candidatos de regresión y tres de clasificación, dos folds y veinte árboles para los algoritmos nuevos. Sus resultados son comprobaciones técnicas y no reemplazan la selección completa.

## 4. Archivos del paquete

Copia el contenido en `C:\Users\PC\Desktop\AppPredict-AI`.

| Ruta relativa | Acción |
|---|---|
| `entrenar_v3.py` | Reemplazar; acepta espacios adicionales opcionales sin cambiar los predeterminados de 2018. |
| `entrenar_2026.py` | Reemplazar; añade el indicador de ampliación y registra versiones/código. Incluye la corrección de pandas. |
| `modelos_boosting.py` | Añadir; adaptadores y construcción de candidatos. |
| `requirements-boosting-2026.txt` | Añadir; versiones fijadas de las dos dependencias. |
| `tests\test_modelos_boosting.py` | Añadir; siete pruebas nuevas. |
| `docs\FASE2_REVISION_SELECCION_2026_Y_BOOSTING.md` | Añadir este informe. |

Se requieren los archivos de preparación y `tests/test_entrenar_2026.py` de las entregas anteriores. No se incluyen datos, librerías binarias ni modelos entrenados en el ZIP.

Si un candidato nuevo usa los adaptadores, su joblib requiere conservar `modelos_boosting.py` en el proyecto y las versiones correspondientes de CatBoost/XGBoost. Se verificó la carga desde un proceso nuevo con ese módulo disponible. No se afirma que sea un archivo completamente independiente de código o dependencias.

## 5. Instalación y pruebas en tu PC

Usa tu venv actual. Primero copia los archivos del paquete; después:

```powershell
python -m pip install -r .\requirements-boosting-2026.txt
python -m pip check
python -m unittest discover -s .\tests -p test_modelos_boosting.py -v
```

Versiones fijadas: CatBoost 1.2.10 y XGBoost 3.4.1. Se comprobó mediante resolución de paquetes que existen ruedas binarias para Python 3.12 / Windows x64 de ambas versiones. La disponibilidad de las ruedas no sustituye las pruebas de ejecución en tu Windows. No hace falta actualizar pip ni reemplazar tu requirements-lock.txt para realizar esta comprobación.

Si estas pruebas terminan correctamente, ejecuta la prueba rápida:

```powershell
python .\entrenar_2026.py --prepared .\experiments\v3_2026\preparacion_20261205T031124Z_e3268d32 --quick --boosting-extra --jobs 2
```

Deben aparecer CatBoost y XGBoost en las tablas y conservarse desarrollo=8,857 y reserva=2,215. El manifiesto incluye versiones de ambas dependencias y el hash del módulo adicional. Si falta una dependencia, el programa informa un error en lugar de omitir un algoritmo y presentar una comparación incompleta.

## 6. Selección completa después de las comprobaciones

```powershell
python .\entrenar_2026.py --prepared .\experiments\v3_2026\preparacion_20261205T031124Z_e3268d32 --boosting-extra --jobs 2 2>&1 | Tee-Object -FilePath .\seleccion_2026_boosting.log
```

Se crea otra carpeta única `experiments/v3_2026/seleccion_FECHA_ID/`. La corrida anterior se conserva. Compararemos las tablas completas y sus variaciones antes de decidir si se congela la selección, se calibra dentro de desarrollo o se investiga otra hipótesis. No se necesitan volver a preparar los datos ni volver a evaluar los resultados de 2018.

No se activa ningún modelo en FastAPI ni se copian candidatos a `models/` en esta etapa. La integración del perfil 2026 en la web sigue pendiente y debe distinguir sus seis entradas del perfil anterior.

## 7. Pruebas realizadas para esta entrega

Pasaron **31 pruebas**: las 24 anteriores y siete nuevas para las dependencias y adaptadores. Las nuevas verifican:

1. Etiquetas originales, probabilidades, orden de clases y etiquetas sklearn de ambos clasificadores.
2. Los cuatro regresores y sus scorers MAE.
3. Validación cruzada de ambos clasificadores con objetivos de texto.
4. Presupuestos y clonación de todos los parámetros de las variantes.
5. Carga joblib y predicciones iguales en otro proceso con el módulo disponible.
6. Ejecución rápida paralela, conservación de la reserva y registro de versiones.
7. Propagación de los espacios nuevos dentro de CV anidada sin usar apps reservadas.

También se ejecutó la prueba rápida con el dataset real preparado y la selección completa de todas las configuraciones sobre 120 filas sintéticas. Ninguno de esos resultados se presenta como evaluación final ni como superioridad de CatBoost/XGBoost en el proyecto.

Entorno de ejecución de estas comprobaciones: Linux, Python 3.12.16, sklearn 1.8.0, pandas 2.2.3, NumPy 2.3.5 y joblib 1.5.3, con CatBoost 1.2.10 y el paquete CPU de XGBoost 3.4.1. La instalación indicada para Windows usa el paquete estándar XGBoost con `device=cpu`. Se registrarán tus versiones reales en cada ejecución. Se mantiene pendiente verificar tu combinación exacta de librerías y Windows.

No se ejecutó una selección completa real con las familias nuevas ni se midieron las 2,215 apps de holdout. Todavía no hay métricas finales de esas familias en el dataset 2026. La Fase 2 sigue abierta.

## Referencias primarias

- [Objetivos de XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html).
- [Instalación de XGBoost](https://xgboost.readthedocs.io/en/stable/install.html).
- [CatBoostClassifier y orden de classes_](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier).

Las cifras de la selección auditada provienen del ZIP recibido; las referencias sustentan las decisiones de integración de las APIs, no aportan métricas del proyecto.
