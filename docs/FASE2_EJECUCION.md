# AppPredict AI v3.0 — Ejecutar la Fase 2 en Windows

Este paquete mejora el script de experimentación. Los modelos definitivos v3 siguen pendientes. No contiene cambios en la web ni modelos para sustituir los activos.

## 1. Copiar los archivos

Conserva aparte tu copia anterior de `entrenar_v3.py`. Copia el contenido del ZIP dentro de:

`C:\Users\PC\Desktop\AppPredict-AI`

Las rutas finales deben ser:

- `C:\Users\PC\Desktop\AppPredict-AI\entrenar_v3.py`
- `C:\Users\PC\Desktop\AppPredict-AI\tests\test_entrenar_v3.py`
- `C:\Users\PC\Desktop\AppPredict-AI\docs\FASE2_REVISION.md`
- `C:\Users\PC\Desktop\AppPredict-AI\docs\FASE2_EJECUCION.md`

El CSV requerido ya existe: `dataset\googleplaystore.csv`. No uses el CSV limpio, porque ya contiene imputaciones calculadas con todos los datos. No ejecutes de nuevo la última celda de exportación del notebook v2: sobrescribiría `models/`.

## 2. Confirmar rama y entorno

En la terminal PowerShell de VS Code, con tu venv activado:

```powershell
Set-Location 'C:\Users\PC\Desktop\AppPredict-AI'
git branch --show-current
git status --short
python --version
python -c "import sklearn,pandas,numpy,joblib; print('sklearn',sklearn.__version__); print('pandas',pandas.__version__); print('numpy',numpy.__version__); print('joblib',joblib.__version__)"
python -m pip check
```

La rama debe ser `feature/v3-mejoras`. Si aparece otra rama, sitúate en la existente antes de continuar:

```powershell
git switch feature/v3-mejoras
```

No crees otra rama con ese mismo nombre y no hagas checkout de `main` para aplicar estos archivos. Después de copiar es normal que Git muestre los cuatro archivos nuevos o modificados. El script no ejecuta comandos Git.

No se requiere instalar paquetes nuevos. Se reutilizan scikit-learn, pandas, NumPy, joblib, Matplotlib y threadpoolctl (dependencia de scikit-learn). No cambies tu `requirements-lock.txt` por el entorno usado para revisar este paquete.

## 3. Auditoría sin entrenamiento

```powershell
python .\entrenar_v3.py --check-only
```

Debe informar:

- Originales: 10,841.
- Depuradas: 9,659.
- Rating válido: 8,196.
- Nulos antes del pipeline: Size_MB 1,227; Min_Android_Ver 992; demás entradas 0.

Esto no entrena modelos. Genera `auditoria_datos.json` y `ejecucion.json` dentro de una carpeta única `experiments\v3\check_...`.

## 4. Pruebas automáticas y prueba rápida

```powershell
python -m unittest discover -s .\tests -p test_entrenar_v3.py -v
python .\entrenar_v3.py --quick --jobs 2
```

Deben pasar **11 pruebas**. La prueba rápida usa dos folds y solo referencias, Ridge y árbol. Comprueba lectura, pipelines, búsqueda, reporte, matriz, guardado y recarga. Sus cifras NO son métricas finales del proyecto y sus candidatos NO deben copiarse a `models/`.

Si dos procesos saturan tu PC, prueba el mismo comando con `--jobs 1`. El script limita los hilos internos para evitar multiplicar procesos y consumo de memoria. No se recomienda añadir `--jobs -1` en tu equipo de 8 GB; el script solo admite 1 o 2.

El entorno de revisión tenía Python 3.12.16, scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5 y joblib 1.5.3. Tus versiones declaradas son distintas. Por eso debes repetir estas comprobaciones en tu PC con Python 3.12.10 y tus dependencias. No se afirma haber probado esa combinación exacta ni Windows.

## 5. Entrenamiento comparativo completo

Una vez que auditoría y prueba rápida pasen:

```powershell
python .\entrenar_v3.py --jobs 2 2>&1 | Tee-Object -FilePath .\entrenamiento_v3_completo.log
```

Compara las familias implementadas mediante cinco folds, seleccionando el menor MAE para regresión y el mayor F1 Macro para clasificación. El presupuesto predeterminado es de hasta tres configuraciones por familia, incluidas sus configuraciones iniciales; referencias y Gradient Boosting v2 refit quedan fijos.

No asumas una duración: depende del equipo. Conserva abierto PowerShell. Si interrumpes, no hay reanudación automática de los ajustes: se conserva la carpeta con estado `en_proceso`, y una nueva ejecución crea otra carpeta. Un fallo manejado deja estado `fallido` y `error.txt`. Las advertencias del proceso principal se guardan en `advertencias.txt`; las de trabajadores también pueden aparecer en la consola y en el log. Un resultado con advertencias de convergencia requiere revisión aunque termine.

La mejor puntuación de esta CV se usó para seleccionar y puede ser optimista. El diagnóstico histórico del 20 % no es una evaluación independiente.

## 6. Evaluación interna más rigurosa: CV anidada

Para obtener una estimación interna que repita toda la selección dentro de cada fold externo, usa este comando **en lugar del anterior**, si tu equipo y tiempo lo permiten:

```powershell
python .\entrenar_v3.py --nested --jobs 2 2>&1 | Tee-Object -FilePath .\entrenamiento_v3_anidado.log
```

No hace falta ejecutar primero el entrenamiento completo: este comando también produce los candidatos y el diagnóstico histórico. Mantiene cinco folds externos y cinco internos en el 80 % de desarrollo. Con el presupuesto predeterminado hace 875 ajustes internos de CV para las cinco particiones externas de ambas tareas, más la selección final de 175 ajustes y los reajustes correspondientes. Es más costoso que el comando anterior.

No lo confundas con una prueba externa, temporal o realizada con apps de 2026. Si hay que reducir el presupuesto por tiempo, la decisión debe tomarse antes de examinar las nuevas puntuaciones. Por ejemplo, `--search-iterations 2` conserva cinco folds y reduce variantes; no tiene la misma búsqueda que el presupuesto tres y debe documentarse.

## 7. Salidas

Cada ejecución crea una carpeta diferente:

`experiments\v3\completo_FECHAHORA_IDENTIFICADOR\`

La hora del nombre es UTC. El identificador evita reemplazar ejecuciones previas, incluso si empiezan en el mismo segundo. Las pruebas rápidas usan `quick_...`; las auditorías, `check_...`.

| Archivo dentro de la ejecución | Contenido |
|---|---|
| `ejecucion.json` | Estado, versiones, argumentos, hashes, semilla, filas de cada partición y duración. |
| `auditoria_datos.json` | Limpieza, clases, nulos y rangos observados. |
| `comparacion_regresion.csv` | Mejor configuración por familia; MAE, RMSE, R² de CV, SD y resultados por fold. |
| `comparacion_clasificacion.csv` | Mejor configuración por familia; Accuracy, F1 Weighted, F1 Macro de CV, SD y resultados por fold. |
| `busqueda_regresion.csv`, `busqueda_clasificacion.csv` | Todas las configuraciones evaluadas y sus parámetros. |
| `folds_regresion.json`, `folds_clasificacion.json` | Filas originales usadas en cada fold de la búsqueda final. |
| `metricas.json` | Modelos seleccionados, parámetros y diagnóstico histórico; resúmenes anidados si se solicitaron. |
| `historico_matriz_confusion.csv`, `.png` | Filas reales y columnas predichas, orden Baja / Media / Alta. |
| `historico_reporte_clasificacion.csv` | Precisión, recall, F1 y soporte con las etiquetas correctas. |
| `historico_predicciones_regresion.csv`, `historico_predicciones_clasificacion.csv` | Resultados por fila; clasificación incluye probabilidad por clase. |
| `historico_referencias_regresion.csv`, `historico_referencias_clasificacion.csv` | Referencias reajustadas en el mismo split y con el nuevo pipeline. |
| `historico_importancia_regresion.csv`, `historico_importancia_clasificacion.csv` | Importancias descriptivas por permutación. No se generan con `--quick`. |
| `candidato_rating.joblib`, `candidato_popularidad.joblib` | Ganadores por CV ajustados sobre el 80 %, sin integración automática. |
| `advertencias.txt` | Advertencias capturadas en el proceso principal. |
| `anidada_*` y `nested_*` | Métricas, predicciones y trazabilidad de CV anidada; solo con `--nested`. |

Accuracy y las probabilidades en CSV/JSON se guardan como proporciones de 0 a 1; multiplícalas por 100 para expresarlas en porcentaje. MAE/RMSE se expresan en estrellas. La SD entre folds no es un intervalo de confianza.

Los joblib deben mantenerse junto con `ejecucion.json` para conocer las versiones que los generaron. No se garantiza la carga de modelos entre versiones distintas de scikit-learn. Estos pipelines no dependen de clases personalizadas de `entrenar_v3.py`, pero conservan sus dependencias de librerías.

## 8. Qué pruebas se hicieron para esta entrega

- Compilación del script y ejecución de auditoría sin entrenamiento sobre el CSV real.
- Once pruebas automáticas: umbrales y nulos, duplicados y fila inválida, instalaciones inválidas, formatos/precios inválidos, particiones disjuntas y reproducibles, medianas ajustadas solo con el fold de entrenamiento, orden de etiquetas/probabilidades, ajuste de todas las configuraciones de las familias, serialización desde un proceso sin importar el script, aislamiento de selección anidada y scorers/importancias con clases de texto.
- Prueba rápida sobre el CSV real con dos procesos y comprobación de sus salidas.
- Recorrido completo con cinco folds, búsqueda de todas las familias, referencias e importancias sobre **90 filas sintéticas**, solo para comprobar la ejecución. Sus métricas no representan datos reales y no se entregan como resultados académicos.
- Comparación exacta de nombres y objetivos del holdout contra las particiones del dataset limpio v2.

No se ejecutó entrenamiento completo con el CSV real, CV anidada completa del dataset real, pruebas de rutas FastAPI ni entrenamiento de CatBoost/XGBoost. No se entregan artefactos entrenados ni métricas quick/sintéticas como resultados v3.

## 9. Qué revisar y compartir después de ejecutar

Primero confirma el resultado de `--check-only`, las once pruebas y `--quick`. Después elige una ejecución completa (normal o anidada) y conserva su carpeta entera. Para revisar juntos, comparte:

- `ejecucion.json`, `metricas.json` y `auditoria_datos.json`.
- Los dos CSV de comparación y los dos CSV de búsqueda.
- La matriz y el reporte de clasificación.
- `advertencias.txt` y el log de entrenamiento.
- Si ejecutaste `--nested`, los CSV/resúmenes `anidada_*`.

Podemos valorar con esas evidencias si hubo mejora útil. Ganar por unas milésimas en CV no basta para prometer superioridad. Si una referencia resulta mejor, debe conservarse en el análisis y no ocultarse.

No copies todavía los candidatos a `models/`. No hagas `git add .`: primero revisaremos resultados y qué artefactos deben versionarse. Tampoco hagas push. La Fase 2 continúa abierta; al cerrarla prepararemos el commit de esa fase con archivos concretos.
