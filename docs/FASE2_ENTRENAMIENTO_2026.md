# AppPredict AI — Motor de selección para el perfil 2026

Universidad de Huánuco · Fundamentos de Ciencia de Datos · Ing. Fabio Rodríguez.

**Estado:** motor adaptado y verificado; selección completa y evaluación final del dataset real pendientes. Los resultados y modelos activos de 2018 se conservan.

## 1. Qué cambia

Se reutiliza `entrenar_v3.py`: candidatos, presupuestos, funciones de evaluación, búsqueda y validación anidada. Solo se amplían sus funciones de pipeline/búsqueda para recibir listas explícitas de entradas. Cuando no se pasan esas listas, el comportamiento de siete entradas de 2018 continúa siendo el predeterminado. No se modifican variables globales para cambiar de un perfil a otro.

Se añade `entrenar_2026.py` para orquestar el experimento con:

- Categóricas: Category, Content Rating, Type.
- Numéricas: Price, Ad_Supported, In_App_Purchases.
- Identidad: App_ID, que no es predictor.
- Objetivos: Rating y Popularity_Class, que tampoco son predictores.

Los campos de tamaño, Android y Genres del perfil anterior no se inventan ni se envían a este modelo. El formulario web actual continúa vinculado a los modelos activos anteriores; la futura integración tendrá que comunicar qué perfil se usa y mostrar sus entradas reales.

## 2. Preparación de entrada

El motor carga exclusivamente `apps_preparadas.csv` y el manifiesto de la carpeta generada por `preparar_2026.py`. Revisa perfil, seis entradas, conteos, unicidad de App_ID, validez del rating, umbrales de instalaciones, booleanos y coherencia de precio/tipo. No vuelve a construir objetivos mediante reglas aprendidas de resultados del modelo.

Se calcula el hash del CSV preparado y se registran los hashes de sus fuentes originales. Así se puede distinguir una preparación modificada de otra aunque conserve el nombre de carpeta. La comprobación de conteos no equivale a demostrar que todos los bytes coinciden con el CSV original: para eso se conservan los hashes de procedencia y el preparador.

## 3. Una reserva común por aplicación

Se ordenan los App_ID para que la partición no dependa del orden físico del CSV y se usa una sola división estratificada por Popularity_Class, semilla 42:

| Conjunto | Apps |
|---|---:|
| Cohorte USD | 11,072 |
| Desarrollo, aproximadamente 80 % | 8,857 |
| Holdout reservado, aproximadamente 20 % | 2,215 |
| Desarrollo para regresión con objetivo observado | 6,301 |
| Desarrollo para clasificación | 8,857 |

Cada aplicación pertenece al mismo lado de la división para ambas tareas. Las apps sin rating observado permanecen disponibles para clasificación. Las transformaciones se ajustan dentro de los pipelines de cada fold, sin usar la reserva.

El script de selección **no predice, no calcula métricas y no genera importancias sobre el holdout**. La futura evaluación se hará una vez congelados candidatos, entradas, criterios, hiperparámetros y reglas de interpretación. Esta separación es metodológica; los archivos locales no se cifran ni impiden que una persona examine manualmente la reserva.

Se trata de una reserva interna aleatoria de la cohorte USD de 2026, no de validación temporal ni externa, ni de una demostración del éxito de apps inéditas. Puede haber desarrolladores con varias apps repartidas entre conjuntos; este protocolo evalúa apps separadas, no generalización a desarrolladores completamente desconocidos. El conjunto de 2018 tampoco se convierte en prueba nueva.

## 4. Selección y presupuesto

Se mantiene el criterio principal acordado:

- Regresión: menor MAE con recorte de predicciones a [1,5]; también se informa RMSE y R².
- Clasificación: mayor F1 Macro; también se informa Accuracy y F1 Weighted.

Con el presupuesto predeterminado de tres configuraciones por familia hay 24 configuraciones de regresión y 17 de clasificación. La selección normal usa cinco folds: 205 ajustes de CV, más el ajuste final del ganador de cada tarea. Las constantes media/mediana y clase mayoritaria siguen en las tablas.

Se reutilizan Ridge, regresión logística, árbol, Random Forest, Extra Trees, Gradient Boosting y HistGradientBoosting, incluidas las pérdidas absoluta y cuadrática de regresión. El nombre heredado «Gradient Boosting v2 refit» significa hiperparámetros de aquella configuración, entrenados de nuevo sobre el desarrollo de 2026; no carga el joblib de 2018 ni reproduce su evaluación.

La mejor puntuación de CV se usa para seleccionar y puede ser optimista. No se presenta como rendimiento final. Se ofrece `--nested` para estimar, dentro de desarrollo, el procedimiento que repite toda la selección en cada fold externo. Cinco folds externos y cinco internos más la selección final requieren 1,230 ajustes de CV entre ambas tareas, además de los reajustes finales de cada búsqueda. No hace falta ejecutar primero el modo normal si se elige directamente el anidado.

Cambiar presupuestos, familias o criterios después de mirar las puntuaciones de CV forma parte del desarrollo. Consultar el holdout para esas decisiones lo convertiría en datos de desarrollo; por eso esta entrega no expone una operación de evaluación del holdout.

**CatBoost y XGBoost todavía no están incorporados ni evaluados.** No se instalan dependencias nuevas con este paquete. Esa ampliación y la posible calibración deben resolverse antes de abrir la reserva final. No se prometen porcentajes de rendimiento.

## 5. Archivos que copiar

Dentro de `C:\Users\PC\Desktop\AppPredict-AI`:

| Ruta | Acción |
|---|---|
| `entrenar_v3.py` | Reemplazar por la versión compatible con perfiles explícitos; mantiene el modo 2018. |
| `entrenar_2026.py` | Añadir. |
| `tests\test_entrenar_2026.py` | Añadir; seis pruebas nuevas. |
| `docs\FASE2_ENTRENAMIENTO_2026.md` | Añadir este documento. |

Se requiere que `preparar_2026.py` y los archivos de preparación de la entrega anterior estén presentes. No hace falta copiarlos otra vez ni volver a preparar el dataset. No se incluyen CSV originales, modelos entrenados, dependencias ni bases de usuarios en este ZIP.

## 6. Comandos en PowerShell

Mantén tu venv activado y la rama `feature/v3-mejoras`. El ejemplo usa la carpeta de preparación que ya generaste.

### Comprobaciones iniciales

```powershell
python -m unittest discover -s .\tests -p test_entrenar_2026.py -v
python .\entrenar_2026.py --prepared .\experiments\v3_2026\preparacion_20261205T031124Z_e3268d32 --quick --jobs 2
```

Deben pasar seis pruebas nuevas. El modo quick utiliza dos folds y referencias/Ridge/árbol: verifica el circuito técnico y conserva el holdout sin evaluar. Su candidato de regresión puede ser una constante; eso no constituye el resultado completo del experimento.

Opcionalmente se puede auditar la división sin ajustar modelos:

```powershell
python .\entrenar_2026.py --prepared .\experiments\v3_2026\preparacion_20261205T031124Z_e3268d32 --check-only
```

### Selección completa normal

Después de validar las comprobaciones:

```powershell
python .\entrenar_2026.py --prepared .\experiments\v3_2026\preparacion_20261205T031124Z_e3268d32 --jobs 2 2>&1 | Tee-Object -FilePath .\seleccion_2026.log
```

Este modo compara las 41 configuraciones entre ambas tareas mediante cinco folds y deja el holdout reservado. Es el siguiente experimento propuesto antes de valorar las familias adicionales.

### Opción de selección con evaluación anidada en desarrollo

```powershell
python .\entrenar_2026.py --prepared .\experiments\v3_2026\preparacion_20261205T031124Z_e3268d32 --nested --jobs 2 2>&1 | Tee-Object -FilePath .\seleccion_2026_anidada.log
```

Es más costoso. Sus métricas pertenecen al procedimiento de selección sobre desarrollo; el holdout continúa pendiente. Las matrices generadas en este modo se etiquetan como desarrollo anidado. No representan una evaluación en el holdout.

Se mantienen `--task regresion`, `--task clasificacion` y `--search-iterations`. Reducir a `--jobs 1` puede ayudar si tu equipo necesita más memoria. No se fija una duración esperada; la anterior ejecución de 2018 no permite predecir con precisión el tiempo de esta.

## 7. Salidas

Cada ejecución crea una carpeta distinta dentro de `experiments/v3_2026/`, con prefijo `check_`, `quick_` o `seleccion_`.

| Archivo | Contenido |
|---|---|
| `ejecucion.json` | Perfil, código/datos, versiones, argumentos, estado, duración y App_ID de desarrollo/reserva. |
| `metricas_seleccion.json` | Criterio, ganador, parámetros, puntuación de selección, hash del candidato y estado de evaluación pendiente. |
| `comparacion_regresion.csv`, `comparacion_clasificacion.csv` | Mejor configuración por familia, métricas por fold y SD. |
| `busqueda_regresion.csv`, `busqueda_clasificacion.csv` | Todas las configuraciones evaluadas. |
| `folds_*.json` | App_ID de entrenamiento y validación de cada fold. |
| `candidato_rating_2026.joblib`, `candidato_popularidad_2026.joblib` | Pipelines seleccionados y ajustados solo con desarrollo. |
| `advertencias.txt` | Avisos capturados en el proceso principal. El log también puede contener avisos de trabajadores. |
| `anidada_*` y `nested_*` | Resultados del procedimiento anidado, si se solicitó. |
| `desarrollo_anidado_matriz_confusion.csv` y reporte | Solo cuando se ejecuta clasificación anidada; derivados de sus predicciones externas de desarrollo. |

El estado correcto al terminar es `seleccionado_sin_evaluar_holdout`; no es un error ni una evaluación final faltante accidental. Si ocurre un error, se conserva su carpeta con `fallido` y `error.txt`. Interrumpir el proceso no permite reanudar ajustes automáticamente.

Los archivos joblib nuevos no deben copiarse a `models/` todavía. Guardan las seis entradas y dependen de las versiones de las librerías con que se entrenen. La aplicación de siete entradas requiere una integración posterior explícita y conservar el recorte de rating.

## 8. Pruebas realizadas

Se ejecutaron **24 pruebas**: las doce del entrenamiento anterior, las seis de preparación y las seis nuevas de este motor. Las nuevas comprueban:

1. Independencia de las columnas de los perfiles de 2018 y 2026.
2. Rechazo de objetivos, identidad y perfiles incoherentes.
3. Reserva común, disjunta y reproducible al reordenar el CSV.
4. Que categorías y objetivos presentes solo en holdout no intervienen en el ajuste.
5. Que la CV anidada moderna excluye la reserva y conserva App_ID en las predicciones.
6. Que la prueba CLI con dos procesos no publica resultados del holdout.

También se ejecutaron check y quick con el dataset real preparado, y el recorrido anidado completo con todas las familias sobre 120 filas sintéticas, con una configuración por familia para comprobar el flujo. Los resultados sintéticos o quick no se presentan como métricas finales.

El entorno de verificación tenía Python 3.12.16, scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5 y joblib 1.5.3. Tus versiones de Windows deben verificarse con los comandos iniciales. No se ejecutó la selección completa con el dataset real ni se midió su holdout.

## 9. Próximo punto de revisión

Compararemos los resultados de selección con referencias sobre las mismas particiones y observaremos el desempeño por clase y rango de rating cuando haya predicciones anidadas. Las métricas de poblaciones distintas (2018 frente a 2026) se conservarán separadas. Antes de una evaluación final se cerrará la lista de modelos, incluida la decisión sobre CatBoost/XGBoost y calibración.

La Fase 2 sigue abierta. No se hacen commits de fase completada ni push en esta entrega.

Referencias primarias: [validación cruzada y reserva de prueba](https://scikit-learn.org/stable/modules/cross_validation.html), [persistencia de modelos](https://scikit-learn.org/stable/model_persistence.html).
