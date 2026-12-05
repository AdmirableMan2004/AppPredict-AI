# Fase 4 — Predicción 2026, escenarios e informes

Base de trabajo: Fase 3 confirmada en la PC y commit `4cd78ea` en `feature/v3-mejoras`.
Se conserva el diseño aprobado: sidebar oscuro, contenido claro, tarjetas blancas
y acentos azul/violeta. La Fase 4 requiere las pruebas funcionales en Windows antes de su commit.

## Qué incluye

1. Activación de copias verificadas de XGBoost MAE y Extra Trees en una carpeta
   nueva. Se conservan sus parámetros, entrenamiento en desarrollo y métricas finales.
2. Formulario 2026 con seis entradas: Category, Content Rating, Type, Price,
   Ad_Supported e In_App_Purchases. El nombre es un identificador, no un predictor.
3. Comparador de dos escenarios con los mismos candidatos y protocolo. Presenta
   diferencias de estimación sin afirmar mejoras reales o causalidad.
4. Orientaciones según distribución, precio, publicidad y compras; sin promesas
   causales ni porcentajes de cobertura Android inventados. Las reglas históricas
   conservan su funcionamiento, con textos más prudentes para nuevos análisis.
5. Historial conjunto de la cuenta, con perfil 2018/2026, filtro por perfil,
   detalle de predicciones modernas y fechas de presentación en Lima.
6. PDF individual y de comparación, con entradas, probabilidades, modelos,
   protocolo, evidencia global y limitaciones. Los reportes guardados se generan
   desde su resultado registrado, sin recalcular con el modelo activo del momento.

El perfil 2018 mantiene su formulario y sus modelos originales. No se inventan
Size_MB, Min_Android_Ver o Genres para las apps del perfil moderno.

## Persistencia y protección de reportes

Se añade `predictions_2026`, vinculada a los usuarios existentes. La aplicación
crea esa tabla al iniciar; no reconstruye ni elimina `prediction_history`, no
cambia sus columnas y no rellena datos técnicos ficticios. Los registros históricos
se siguen leyendo desde su tabla original.

Las predicciones 2026 de cuentas autenticadas conservan las seis entradas, rating
original y limitado a [1,5], probabilidades, orientaciones, identificación y versiones
de los modelos. Los dos escenarios se guardan en una transacción, con un identificador
de comparación común. Un error en B no deja guardado A.

Sin sesión se puede predecir, comparar y exportar el resultado actual a PDF, pero
no se guarda en una cuenta. Para exportar ese resultado temporal el servidor
valida y vuelve a calcular las mismas entradas con el mismo protocolo, sin
persistirlas. Si cambió el protocolo, solicita recalcular antes de exportar.

Se adelantaron dos correcciones de la Fase 5 necesarias para los nuevos reportes:
verificar el propietario de descargas históricas y modernas, y retirar la clave
de sesión fija del código. Un reporte ajeno o solicitado sin sesión por su ID
devuelve 404. Las descargas usan nombres de archivo seguros, y el contenido textual
se escapa antes de incorporarlo al PDF.

El secreto de sesión se toma de `APPPREDICT_SESSION_SECRET`, si existe y tiene
al menos 32 caracteres. En desarrollo, si no existe esa variable, se genera una
clave aleatoria persistente en `.apppredict_session_secret`. No se imprime en consola
y queda excluida de Git. Conservar ese archivo local y no compartirlo. Al cambiar
la clave inicial será necesario volver a iniciar sesión; las cuentas y registros
permanecen en SQLite.

Las fechas almacenadas siguen siendo UTC. Solo su presentación se convierte a
America/Lima, incluyendo los registros de 2018. Se actualizó el generador de
fechas por defecto conservando UTC y evitando el uso obsoleto de utcnow().

## Archivos de esta entrega

Todos los destinos son relativos a `C:\Users\PC\Desktop\AppPredict-AI`.

| Ruta | Cambio |
|---|---|
| `.gitignore` | Conserva reglas anteriores y excluye secreto y respaldos locales |
| `activar_modelos_2026.py` | Nuevo: activación, comprobación y respaldo SQLite |
| `app/predictor_2026.py` | Nuevo: carga verificada, validación e inferencia |
| `app/predicciones_2026.py` | Nuevo: formulario, comparación, persistencia y descargas |
| `app/runtime_config.py` | Nuevo: secreto de sesión |
| `app/historial_unificado.py` | Nuevo: lectura de ambos perfiles y fechas Lima |
| `app/models_db.py` | Añade tabla moderna; conserva las tablas anteriores |
| `app/main.py` | Integra rutas, inicio, historial y control de propietario histórico |
| `app/recommender.py` | Orientaciones modernas y textos históricos revisados |
| `app/pdf_generator.py` | PDF individuales, históricos y de comparación |
| `app/templates/formulario_2026.html` | Nuevo: seis entradas y escenarios A/B |
| `app/templates/resultado_2026.html` | Nuevo: resultados, evidencia y exportación |
| `app/templates/base.html` | Navegación moderna, comparador y acceso al histórico |
| `app/templates/index.html` | Perfil principal y resumen propio sin mezclar promedios entre perfiles |
| `app/templates/historial.html` | Perfil, filtro, detalle y fecha local |
| `app/templates/analizar.html` | Conserva formulario histórico; enlaza al moderno |
| `app/templates/paneles.html` | Actualiza el aviso sobre disponibilidad del formulario moderno |
| `app/static/predicciones_2026.js` | Precio gratuito/pago, copiar A en B y estado de envío |
| `app/static/app_v3.css` | Permite desplazar el menú ampliado en pantallas de poca altura |
| `tests/test_fase4.py` | Nuevo: 14 pruebas de inferencia e integración HTTP/ASGI |
| `tests/test_paneles_v3.py` | Aísla el secreto durante las pruebas anteriores |
| `docs/FASE4_IMPLEMENTACION.md` | Estas instrucciones |
| `docs/FASE4_PRUEBA_INFERENCIA_2026.json` | Comprobación con tres escenarios manuales; no es una nueva evaluación |

El ZIP incluye solo estos archivos. No contiene bases de datos, secretos, modelos
simulados de producción ni una copia adicional de los candidatos.

## Instalación: copiar primero, comandos después

1. Detener Uvicorn con Ctrl+C. Mantener activa la rama `feature/v3-mejoras`.
2. Extraer el ZIP dentro de la raíz del proyecto, conservando carpetas y reemplazando
   los archivos de la tabla. Incluir `.gitignore`; el estado anterior está en `4cd78ea`.
3. Con venv activo, ejecutar:

```powershell
python -m unittest discover -s .\tests -p test_fase4.py -v
```

Esperado: 14 pruebas y OK. Las cuentas, modelos pequeños y bases usados por esas
pruebas son sintéticos y temporales; no se abre la base de datos personal.
No se requieren dependencias nuevas en el entorno que ya tiene el proyecto.

4. Si las pruebas pasan, activar los candidatos previamente evaluados:

```powershell
$prep2026 = ".\experiments\v3_2026\preparacion_20261205T031124Z_e3268d32"
$sel2026 = ".\experiments\v3_2026\seleccion_20261205T035005Z_8b66ad22"
python .\activar_modelos_2026.py --prepared $prep2026 --selection $sel2026
```

Se comprueban datos, protocolo, versiones, candidatos y resultados finales antes
de publicar la configuración. No se entrena, se busca otro ganador ni se vuelve
a predecir el holdout. Las métricas se contrastan con sus CSV exportados.

Las copias verificadas se guardan en `models/v3_2026/congelado_<identificador>/` y
la configuración activa en `models/v3_2026/activo.json`. El programa verifica que
los archivos originales directamente bajo `models/` permanezcan idénticos.
Si había una copia diferente dentro de una carpeta congelada, no se sobrescribe.

Si existe `app_predict.db`, se crea un respaldo consistente mediante la API de
SQLite en `backups/app_predict_antes_fase4_<fechaUTC>.db`. Los respaldos quedan
excluidos de Git. Se hace antes de iniciar la aplicación con la tabla nueva.
Ante un error de activación, conservar la salida para revisarla antes de iniciar.

5. Cuando la activación termine correctamente:

```powershell
python -m uvicorn app.main:app --reload
```

Volver a iniciar sesión si la sesión anterior caducó por el cambio de clave.
Actualizar con Ctrl+F5 si el navegador conserva contenido anterior.

## Comprobación funcional en la PC

1. Abrir http://127.0.0.1:8000/analizar-2026. Debe solicitar seis características,
   además del nombre. No debe solicitar tamaño, Android o género.
2. Probar EDUCATION, Everyone, gratuita, precio 0, publicidad Sí y compras No.
   En la comprobación de integración se obtuvo aproximadamente rating 4.39,
   popularidad Media y probabilidad asignada 44.19%. Son salidas de ese escenario,
   no una medida de exactitud ni un resultado futuro observado.
3. Con sesión iniciada, comprobar que aparezca en el historial con perfil 2026.
   Los dos registros históricos previos deben seguir disponibles con perfil 2018.
4. Descargar el PDF nuevo y uno histórico. Verificar perfil, características,
   modelos, probabilidades y fecha Lima. El nuevo reporte no debe mencionar
   Gradient Boosting como algoritmo de los candidatos de 2026.
5. En http://127.0.0.1:8000/comparador, copiar A en B: con entradas iguales, la
   diferencia debe ser cero. Después cambiar publicidad o compras de B y comparar.
6. Descargar el PDF conjunto y comprobar que incluya ambos escenarios.
7. Probar el filtro de perfil del historial y el detalle de un análisis moderno.
8. Verificar que el formulario histórico siga accesible desde su enlace propio.

El máximo de precio se obtiene de desarrollo: 49.99 USD en esta cohorte. Se valida
que Free tenga precio 0 y Paid precio positivo, que los números sean finitos y que
categorías y banderas pertenezcan a las opciones admitidas. Son restricciones de
entrada para evitar valores fuera del soporte considerado; no optimizan el modelo.

## Pruebas realizadas

- 63 pruebas satisfactorias en Linux con el entorno de desarrollo inicial.
- Las mismas 63 pruebas pasaron con sklearn 1.9.1, pandas 3.1.2, numpy 2.5.5,
  joblib 1.6.0, CatBoost 1.2.10 y XGBoost CPU 3.4.1, coincidentes con las versiones
  declaradas en el entrenamiento. Python fue 3.12.16 frente a 3.12.10 de la PC.
- Después del ajuste final de fuente PDF y protección de exportación, las 14
  pruebas nuevas volvieron a pasar con esas versiones coincidentes.
- Activación real completa y tres inferencias manuales con los candidatos recibidos,
  verificando sus hashes y las versiones antes de deserializar.
- El CSV y manifiesto de preparación se reconstruyeron con las mismas versiones
  y CRLF: ambos SHA256 coincidieron exactamente con los registrados en Windows.
- PDF individuales, de comparación e históricos comprobados mediante extracción
  de texto. Se revisó además el renderizado de una página con fuente incrustada.
- Sintaxis del JavaScript comprobada con Node.

Las pruebas nuevas cubren datos inválidos antes de inferir, nombre fuera de las
features, orden de probabilidades, rechazo de alteraciones/versiones, persistencia
del perfil moderno, visitantes sin persistencia, comparación atómica, propietario
de reportes, conservación histórica, fecha Lima, rechazo de cookies firmadas con
la antigua clave fija, secreto persistente y copia/respaldo de activación.
Los modelos sintéticos se usan solo dentro de las pruebas.

La activación real verificada y las inferencias no reentrenan ni producen nuevas
métricas de rendimiento. La evidencia académica sigue siendo la reserva final
auditada: MAE 0.345187, R² 0.041028, F1 Macro 0.483787 y accuracy 51.7833%.
No se han usado los resultados del comparador para ajustar candidatos.

La revisión visual e interactiva completa de estas pantallas nuevas queda pendiente
en el navegador de la PC. No se declara completada por las pruebas de servidor.
La Fase 4 se cierra y se registra su commit después de esa comprobación.

## Pendientes posteriores

Se conserva la Fase 5 para la revisión integral de registro/login, validaciones
del perfil histórico, protección CSRF, cookies para un despliegue HTTPS, manejo
de errores y pruebas completas de persistencia. Las dos correcciones adelantadas
no equivalen a una auditoría completa de seguridad.
La Fase 6 incluye README general, informe, PPT, demostración y publicación tras
las pruebas. Por ahora no ejecutar git push.

Referencias oficiales utilizadas:
- https://scikit-learn.org/stable/model_persistence.html
- https://fastapi.tiangolo.com/tutorial/request-forms/
- https://docs.python.org/3/library/sqlite3.html#sqlite3.Connection.backup
