# AppPredict AI v3.0 — Resultados y límites de la Fase 2

Universidad de Huánuco — Fundamentos de Ciencia de Datos

Docente: Ing. Fabio Rodríguez.

## Estado del trabajo

Se completaron la selección de algoritmos y la evaluación final interna del perfil
2026. Los candidatos quedan congelados como evidencia del experimento. Esta fase
produce resultados reproducibles y limitaciones documentadas; no demuestra alta
capacidad para anticipar el desempeño comercial de nuevas aplicaciones.

La revisión técnica de los resultados permite cerrar la Fase 2. Queda pendiente
registrar el commit local en `feature/v3-mejoras` antes de continuar con la Fase 3.
No se ha realizado push ni activado estos candidatos en la aplicación web.

Evaluación realizada el 4 de diciembre de 2026 a las 23:12, hora de Lima
(`2026-12-05T04:12:32Z` en el manifiesto).

## Datos y metodología

- Fuente moderna: conjunto Google Play Store App Dataset 2026, conservado aparte
  del conjunto histórico de 2018.
- Cohorte: 11072 aplicaciones únicas con moneda USD. Desarrollo: 8857;
  reserva interna común para ambas tareas: 2215 aplicaciones.
- Identidad y separación por App_ID, no por título. Un mismo paquete no aparece
  a la vez en desarrollo y reserva.
- Seis entradas: Category, Content Rating, Type, Price, Ad_Supported e In_App_Purchases.
  No se inventaron Size_MB, Min_Android_Ver ni Genres ausentes en la fuente moderna.
- Regresión: 7870 ratings observados; 6301 en desarrollo y 1569 en reserva.
  Los 646 registros reservados sin rating válido no se evalúan para esa tarea.
  No se imputan los objetivos ausentes.
- Popularidad: Baja si Installs < 10000; Media de 10000 a 100000 inclusive;
  Alta si Installs > 100000.
- Comparación de 36 configuraciones de regresión y 23 de clasificación,
  con cinco particiones de validación cruzada en desarrollo.
- Preprocesamiento dentro de los pipelines y de cada fold. Selección por MAE
  para regresión y F1 Macro para clasificación.
- Selección sin CV anidada en 2026. La CV anidada histórica pertenece al perfil 2018.
  Las puntuaciones usadas para elegir se conservan como selección CV y pueden ser optimistas.
- Candidatos, parámetros, versiones, datos, partición y procedimiento fijados en
  el protocolo antes de evaluar la reserva interna.
- Evaluación final sin reajustar candidatos; referencias ajustadas solo con desarrollo.
  Las predicciones de rating se limitan a [1,5], igual que durante la selección.

Se mantuvieron los pipelines con OneHot y escalado para todos los algoritmos;
no se evaluó el tratamiento nativo de variables categóricas de CatBoost.
La búsqueda de hiperparámetros tuvo un presupuesto limitado: no demuestra que se
haya encontrado el mejor modelo posible entre todas las configuraciones existentes.

## Selección y evaluación final, por separado

| Tarea | Candidato fijado | Selección CV | Reserva interna final |
|---|---|---:|---:|
| Regresión | XGBoost MAE | MAE 0.347570 | MAE 0.345187 |
| Clasificación | Extra Trees | F1 Macro 0.471535 | F1 Macro 0.483787 |

La pequeña diferencia de MAE CV frente a Gradient Boosting MAE
(aproximadamente 0.000239 estrellas) no demuestra superioridad estadística.
No se cambia el ganador después de observar la reserva.

## Regresión: resultado final

| Modelo | MAE en estrellas ↓ | RMSE en estrellas ↓ | R² ↑ |
|---|---:|---:|---:|
| XGBoost MAE | 0.345187 | 0.505006 | 0.041028 |
| Referencia mediana | 0.359427 | 0.530149 | -0.056842 |
| Referencia media | 0.378518 | 0.515767 | -0.000279 |

La reducción de MAE frente a la mediana es de 0.014240 estrellas, aproximadamente
3.96% relativo. Es una reducción del error, no un porcentaje de exactitud.
R² = 0.0410 indica una capacidad explicativa baja en esta reserva; no significa
que el modelo tenga 4.1% de accuracy.

El MAE global oculta diferencias importantes:

| Rating real | Apps | Rating real medio | Rating estimado medio | MAE |
|---|---:|---:|---:|---:|
| De 1 a 3 | 52 | 2.5385 | 4.3305 | 1.7920 |
| Mayor de 3 hasta 4 | 280 | 3.6867 | 4.3151 | 0.6284 |
| Mayor de 4 hasta 5 | 1237 | 4.5091 | 4.3883 | 0.2203 |

El 78.84% de las apps evaluadas tiene rating superior a 4. Las predicciones se
concentran entre 3.8131 y 4.7397. En las 52 apps con rating de 1 a 3 se observa una
sobreestimación importante. Por tanto, el candidato no es fiable para identificar
apps mal calificadas a partir de estas seis entradas. El gráfico real/predicho
confirma esta concentración. No atribuir una causa única a partir de este diagnóstico.

## Popularidad: resultado final

| Métrica | Extra Trees | Referencia mayoritaria |
|---|---:|---:|
| Accuracy ↑ | 51.7833% | 52.0090% |
| F1 Macro ↑ | 0.483787 | 0.228096 |
| F1 Weighted ↑ | 0.530185 | 0.355892 |
| LogLoss ↓ | 0.974062 | 1.019868 |
| Brier multiclase ↓ | 0.582161 | 0.611901 |

La referencia prior siempre predice Alta; sus probabilidades son las frecuencias
de las tres clases en desarrollo. Extra Trees logra 1147 aciertos, frente a 1152
de la referencia. Su aporte se refleja en reconocer también Baja y Media, con
mejores F1 y métricas probabilísticas; no en una mayor accuracy global.

Matriz de confusión: filas reales, columnas predichas.

| Real / Predicha | Baja | Media | Alta | Total real |
|---|---:|---:|---:|---:|
| Baja | 265 | 113 | 76 | 454 |
| Media | 252 | 210 | 147 | 609 |
| Alta | 273 | 207 | 672 | 1152 |

| Clase | Precision | Recall | F1 |
|---|---:|---:|---:|
| Baja | 33.54% | 58.37% | 0.4260 |
| Media | 39.62% | 34.48% | 0.3687 |
| Alta | 75.08% | 58.33% | 0.6566 |

Media presenta el menor recall: 252 de sus 609 apps se clasificaron como Baja.
De las 790 predicciones Baja, 265 fueron correctas. Por ello, una salida Baja
no debe presentarse como un diagnóstico concluyente de fracaso comercial.
F1 Macro es un promedio por clase, no un porcentaje de predicciones correctas.

## Importancia por permutación

Cinco repeticiones, solo para describir los candidatos congelados:

| Entrada | Aumento medio de MAE al permutar | Disminución media de F1 Macro al permutar |
|---|---:|---:|
| Category | 0.027457 | 0.075418 |
| Content Rating | 0.004590 | 0.023195 |
| Type | 0.000000 | 0.001160 |
| Price | 0.000244 | 0.000721 |
| Ad_Supported | 0.005880 | 0.040445 |
| In_App_Purchases | 0.006280 | 0.070656 |

Category tiene el mayor efecto individual en ambos candidatos. En popularidad
tienen también efecto In_App_Purchases y Ad_Supported. Estas asociaciones no
demuestran causalidad: no se puede afirmar que añadir publicidad o compras hará
que una aplicación obtenga más descargas.
Un efecto pequeño o cero de Type/Price no demuestra que carezcan de relevancia
general; es un resultado condicionado a estos datos y modelos.
Las importancias no son porcentajes que deban sumar 100%.

Permutar Type y Price por separado puede crear combinaciones que no respetan su
relación original, por ejemplo Free con precio positivo. Además, entradas
relacionadas pueden compartir información. Las importancias se interpretan con
esas limitaciones y no se usan para seleccionar entradas después de abrir la reserva.

## Probabilidades y comunicación al usuario

Se mantuvieron las probabilidades sin calibrar. LogLoss y Brier mejoran frente a
la referencia, pero eso no demuestra calibración perfecta.
Por ejemplo, en el intervalo (0.5,0.6] hay 377 apps: probabilidad máxima media
53.22% y frecuencia observada de acierto 67.11%. En (0.8,0.9] hay solo 46 apps:
82.96% de probabilidad máxima media y 93.48% de acierto. Son diagnósticos descriptivos
de esta muestra, no garantías para nuevos casos ni motivo para ajustar usando esta reserva.

Texto recomendado para futuras pantallas y PDF:

> Estimación exploratoria basada en aplicaciones publicadas del dataset 2026.
> La probabilidad mostrada corresponde a la clase asignada por el modelo y no
> equivale a una probabilidad de éxito comercial. El modelo de calificación
> tiene capacidad explicativa limitada y puede sobreestimar apps con ratings bajos.

Las sugerencias por reglas deben identificarse como orientaciones basadas en
asociaciones, sin prometer cambios causales en calificación o popularidad.

## Auditoría realizada sobre el ZIP final

Se verificaron el protocolo congelado, el código declarado del evaluador,
las versiones registradas, los candidatos y la partición frente a la selección.
Se comprobaron los App_ID únicos y su pertenencia a la reserva, sin cruces con desarrollo.
Se recalcularon las métricas de candidatos y referencias desde los CSV, las matrices,
el reporte por clase, el recorte de rating, los errores, los tramos y los intervalos
de probabilidad. También se comprobaron las medias y desviaciones de las cinco
repeticiones de importancia exportadas. Todas estas verificaciones coincidieron.

No se reentrenó ni se volvieron a generar predicciones sobre la reserva.
La permutación no se volvió a ejecutar; se comprobaron sus agregados exportados.
Las constantes y probabilidades de referencia se contrastaron con los CSV y
metadatos recibidos. El ZIP no contiene los datos completos de desarrollo para
recalcular esas constantes desde cero en esta auditoría.

El registro de hashes y comprobaciones está en `docs/auditoria_final_2026.json`.
Las pruebas del desarrollo incluyen 41 pruebas satisfactorias en el entorno de
verificación y las 10 pruebas nuevas ejecutadas correctamente en la PC del usuario.
Las pruebas sintéticas no se presentan como resultados del dataset real.

## Alcance científico y separación del histórico

- Esta es una única evaluación interna aleatoria por aplicación. No es validación
  externa, temporal, por desarrollador ni específica de Perú.
- Las apps ya estaban publicadas; no se observó un experimento de lanzamiento
  ni un horizonte fijo de descargas o rating desde la publicación.
- USD es un filtro de moneda; no identifica por sí solo un mercado estadounidense.
- La regresión solo representa el subconjunto con rating observado.
- La selección de apps de la fuente y su cobertura limitan la generalización.
- El R² bajo y los errores por tramo limitan el uso del estimador de calificación.
- Las métricas históricas de 2018 y estas métricas de 2026 usan poblaciones,
  entradas y procedimientos diferentes. No prueban por sí solas una mejora temporal.
- La reserva ya fue utilizada. Se conservan los resultados y el protocolo; cualquier
  nuevo ciclo de ajuste necesitaría otra evaluación independiente para una nueva conclusión final.

## Siguiente trabajo

La Fase 3 debe presentar dos paneles: exploración de datos y evaluación de modelos.
Los resultados históricos, selección CV 2026 y reserva final 2026 se mostrarán por
separado. El panel final incluirá referencias, matriz por clase, errores por tramo,
importancias y avisos de alcance.

La integración del formulario corresponde a la Fase 4: seis entradas para el perfil
moderno y conservación separada del perfil histórico. Las comprobaciones de seguridad
de usuarios/reportes siguen pendientes para la Fase 5; no se consideran resueltas
por haber completado el trabajo de Machine Learning.

Antes del commit, revisar `git branch --show-current` y `git status --short`.
La rama prevista es `feature/v3-mejoras`. Se seleccionarán explícitamente los archivos
de código, pruebas y documentación. Se conservarán localmente los datos originales,
los experimentos y el registro de evaluación. No realizar push hasta completar las
pruebas de las siguientes fases y la revisión de los archivos que se publicarán.
