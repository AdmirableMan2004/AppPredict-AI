# AppPredict AI v3.0: cierre de seleccion y evaluacion interna 2026

Se reviso el archivo Resultados_2026_boosting.zip, correspondiente a
`experiments/v3_2026/seleccion_20261205T035005Z_8b66ad22`.
La seleccion termino correctamente. La evaluacion del holdout sigue pendiente.
Este paquete permite realizarla en el mismo entorno de Windows del entrenamiento.

## Revision de los resultados recibidos

Se verificaron los SHA256 de ambos candidatos y de los tres archivos de entrenamiento;
la particion coincide con la seleccion anterior. Los folds no comparten aplicaciones
entre entrenamiento y validacion ni incluyen aplicaciones reservadas.
Se recalcularon las medias y desviaciones de las cinco particiones para las
36 configuraciones de regresion y 23 de clasificacion. El archivo de advertencias esta vacio.
La verificacion se realizo sobre CSV, JSON y hashes; no se deserializaron los modelos
del usuario en un entorno con una version distinta de scikit-learn.

Estas cifras son de **seleccion CV**, no de evaluacion final:

| Tarea | Modelo | Criterio de seleccion | Otros resultados CV |
|---|---|---:|---|
| Regresion | XGBoost MAE | MAE 0.347570 estrellas | RMSE 0.509917; R2 0.023824 |
| Regresion | Gradient Boosting MAE | MAE 0.347810 | Diferencia frente a XGBoost: aproximadamente 0.000239 estrellas |
| Regresion | Referencia mediana | MAE 0.360752 | RMSE 0.533066; R2 -0.066786 |
| Clasificacion | Extra Trees | F1 Macro 0.471535 | Accuracy 50.59%; F1 Weighted 0.514874 |
| Clasificacion | Referencia mayoritaria | F1 Macro 0.228114 | Accuracy 52.02%; F1 Weighted 0.355964 |

El criterio fijado para regresion fue MAE, no R2. Los modelos con perdida cuadratica
obtuvieron otros compromisos entre metricas; no se cambia de criterio para presentar
un resultado mas favorable. El R2 del candidato sigue siendo bajo.
La diferencia de MAE entre XGBoost y Gradient Boosting es muy pequena y no demuestra
superioridad estadistica. La desviacion entre folds no es un intervalo de confianza.
Extra Trees mejora F1 Macro frente a la referencia pero tiene menor accuracy.
No se debe presentar como una mejora en todas las metricas.

La seleccion no uso CV anidada en 2026. La reserva final permite una medicion separada
de la seleccion si se conserva el protocolo y no se vuelve a ajustar con sus resultados.
La validacion anidada anterior de 2018 pertenece a otro perfil, no valida los candidatos de 2026.

## Decisiones fijadas antes de abrir la reserva

- Cohorte USD: 11072 aplicaciones unicas; desarrollo 8857; reserva comun 2215.
- Regresion: 6301 ratings observados en desarrollo. En la reserva solo se evaluaran
  ratings observados; no se imputan objetivos ausentes.
- Seis entradas: Category, Content Rating, Type, Price, Ad_Supported, In_App_Purchases.
- XGBoost: absolute_error, 300 arboles, profundidad 7, learning_rate 0.1,
  l2_regularization 10.0, random_state 42.
- Extra Trees: 100 arboles, max_depth 15, min_samples_leaf 3,
  max_features sqrt, class_weight balanced, random_state 42, n_jobs 1.
- No se reajustan los pipelines seleccionados ni sus preprocesadores.
- Referencias de regresion: media y mediana aprendidas solo de desarrollo.
- Referencia de clasificacion: DummyClassifier prior, entrenado solo en desarrollo.
  Predice la clase mayoritaria, igual que most_frequent; para log-loss y Brier usa
  las frecuencias de desarrollo en vez de probabilidades 0/1.
- Rating limitado a [1,5], como durante seleccion. Se conservan predicciones originales.
- Metricas: MAE, RMSE, R2; Accuracy, F1 Macro, F1 Weighted, LogLoss y Brier multiclase.
  Brier se define como la media de la suma de los tres errores cuadrados, rango 0 a 2.
- Orden de tablas y probabilidades: Baja, Media, Alta. LogLoss se alinea explicitamente
  con el orden alfabetico que espera scikit-learn.
- Probabilidades sin calibrar. No son porcentajes de exito comercial o exactitud individual.
- Permutacion: cinco repeticiones, semilla 42, sin paralelismo. Uso descriptivo;
  no seleccionar variables o reajustar modelos con esta reserva.

El JSON entregado fija los hashes de la seleccion, candidatos, datos, preparacion,
codigo y particion. Tambien fija las versiones y el evaluador. Es una congelacion
local del procedimiento, no un registro externo de preregistro cientifico.
No modificar esos archivos ni guardarlos con otro formato antes de evaluar.

## Archivos nuevos y ubicacion en Windows

Extraer el ZIP y copiar su contenido conservando estas rutas relativas a
`C:\Users\PC\Desktop\AppPredict-AI`:

1. `evaluar_2026.py`
2. `tests/test_evaluar_2026.py`
3. `docs/protocolo_final_2026.json`
4. `docs/FASE2_CONGELACION_Y_EVALUACION_2026.md`

No se reemplazan entrenar_2026.py, entrenar_v3.py, preparar_2026.py ni modelos_boosting.py.
No se copian candidatos dentro de models ni se modifica la aplicacion web.

## Comandos en PowerShell con venv activo

Primero, despues de copiar los cuatro archivos:

```powershell
python -m unittest discover -s .\tests -p test_evaluar_2026.py -v
```

Si las diez pruebas terminan en OK, definir las rutas y verificar:

```powershell
$prep2026 = ".\experiments\v3_2026\preparacion_20261205T031124Z_e3268d32"
$sel2026 = ".\experiments\v3_2026\seleccion_20261205T035005Z_8b66ad22"
python .\evaluar_2026.py --selection $sel2026 --prepared $prep2026 --check-only
```

El mensaje esperado es `Verificacion correcta... Holdout sin evaluar.`
Este modo carga los pipelines propios para inspeccionar esquema y parametros,
pero no realiza fit, predict ni calculo de metricas. La carga del CSV valida su
integridad completa; no significa que las etiquetas esten fisicamente inaccesibles.
Se exige la misma version de sklearn, pandas, numpy, joblib, catboost y xgboost
que figura en el entrenamiento; para Python se exige el mismo major/minor (3.12).
Si aparece un error de versiones o SHA256, conservar los archivos y revisar el mensaje.

Si la verificacion es correcta, ejecutar la evaluacion final:

```powershell
python .\evaluar_2026.py --selection $sel2026 --prepared $prep2026 2>&1 | Tee-Object -FilePath .\evaluacion_final_2026.log
```

No se repite la busqueda de hiperparametros ni la CV. Solo se predice, se ajustan
las referencias simples con desarrollo y se generan analisis y graficos.

## Salidas

Los resultados quedan en:

`experiments/v3_2026/seleccion_20261205T035005Z_8b66ad22/evaluacion_final_2026/`

Incluyen metricas_finales.json, informe Markdown, manifiesto de evaluacion,
protocolo aplicado, predicciones por App_ID y referencias, matriz de confusion
absoluta y normalizada, reporte por clase, grafico de confusion, grafico de rating,
errores por tramos de rating, probabilidades por intervalos e importancias por permutacion.
Las celdas vacias de grupos sin observaciones en los CSV no representan metricas cero.

La importancia positiva representa perdida de score al permutar una entrada;
en regresion el score es -MAE, por lo que la perdida equivale al aumento de MAE.
La importancia no demuestra causalidad y puede repartirse entre variables relacionadas.
Los intervalos de probabilidad son un diagnostico descriptivo de aciertos, no una
calibracion aplicada ni una garantia de confiabilidad.

El registro local en `experiments/v3_2026/evaluaciones/holdout_*.json` impide ejecutar
otro protocolo sobre la misma reserva por accidente. Repetir exactamente la ejecucion
completada devuelve los resultados guardados, verificando sus hashes. Si falla, se
permite reintentar solo el mismo protocolo. No borrar el registro para probar otros modelos;
es una ayuda metodologica local, no un mecanismo contra manipulaciones deliberadas.

Para compartir los resultados una vez terminada la evaluacion:

```powershell
Compress-Archive -Path "$sel2026\evaluacion_final_2026" -DestinationPath .\Resultados_finales_2026.zip
```

## Pruebas realizadas y pendientes

Las 41 pruebas de preparacion, entrenamiento, boosting y evaluacion pasaron en Linux
(Python 3.12.16, sklearn 1.8.0, pandas 2.2.3, numpy 2.3.5, joblib 1.5.3,
CatBoost 1.2.10 y XGBoost CPU 3.4.1). Las diez pruebas nuevas emplean datos sinteticos
y modelos pequenos: separacion de IDs, referencias calculadas solo en desarrollo,
ausencia de refit del candidato, etiquetas/probabilidades, formulas, rechazo de
alteraciones/versiones incompatibles y reutilizacion de resultados.
Estas pruebas no son metricas academicas del dataset real.

Quedan por ejecutar en la PC las diez pruebas nuevas, la verificacion del protocolo
y la evaluacion final con las versiones originales de entrenamiento.
No se han medido aqui las 2215 aplicaciones reservadas ni activado modelos modernos.

## Alcance de las conclusiones

La reserva es interna y aleatoria por aplicacion, no una prueba externa o temporal.
Los datos describen apps publicadas capturadas en 2026; no prueban capacidad de
anticipar desempeno futuro de nuevas apps ni un horizonte fijo desde lanzamiento.
Los ratings corresponden al subconjunto con calificacion observada.
USD es un filtro de moneda, no una demostracion de mercado estadounidense o peruano.
Los resultados de 2018 y 2026 deben documentarse por separado por sus distintas
cohortes y entradas. No usar esta reserva para modificar parametros, calibrar o
elegir otro ganador despues de conocer los resultados.

Tras revisar los resultados finales, se podra cerrar la Fase 2 y preparar la
integracion y los paneles. El formulario moderno debera usar seis entradas; el
perfil historico de siete entradas se conserva separado. No hacer push todavia.

Referencias metodologicas oficiales:
- https://scikit-learn.org/stable/modules/cross_validation.html
- https://scikit-learn.org/stable/model_persistence.html
- https://scikit-learn.org/stable/modules/calibration.html
- https://scikit-learn.org/stable/modules/permutation_importance.html
