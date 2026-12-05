# Fase 3 — Paneles y diseño de AppPredict AI

Implementación sobre la versión original, con el diseño del prototipo interactivo
aportado por el usuario: sidebar azul oscuro, contenido claro, tarjetas blancas,
acentos azul cobalto/violeta y tipografías Inter/JetBrains Mono.
Esta preferencia reemplaza el diseño completamente oscuro indicado al inicio.

## Funciones incluidas

- Nueva estructura visual compartida y menú desplegable para pantallas pequeñas.
- Inicio con cantidad, promedio y últimos análisis de la cuenta autenticada.
  Los visitantes ven un estado sin registros; no se muestran estadísticas de otras cuentas.
- Login con composición dividida, registro y formularios conectados al backend existente.
- Adaptación visual de formulario, resultados e historial conservando los campos y rutas originales.
- `/datos`: cohorte 2026, filtro por categoría, ratings observados/ausentes,
  distribución de popularidad, monetización y resumen por categoría.
- `/evaluacion`: reserva final 2026, comparación de selección CV y referencia
  histórica 2018 en vistas separadas. Matrices absolutas/porcentuales, reporte
  por clase, errores por tramo, importancia por permutación y diagnóstico de probabilidades.
- Tablas con datos disponibles incluso si Chart.js no carga. Los filtros y las
  pestañas interactivas requieren JavaScript.
- Sin historiales de ejemplo, algoritmos simulados en JavaScript, promesas de
  éxito, horizontes de seis meses o porcentajes de cobertura Android inventados.

La predicción del formulario sigue usando los modelos históricos en `models/`.
La integración de seis entradas y candidatos 2026 pertenece a la Fase 4.
Las probabilidades sin calibrar se explican como salidas del modelo; no se
presentan como certeza matemática o probabilidad de éxito comercial.

## Rutas de los archivos entregados

Todos los destinos son relativos a `C:\Users\PC\Desktop\AppPredict-AI`.

| Archivo | Estado / propósito |
|---|---|
| `app/main.py` | Modificado: router de paneles, estadísticas propias del inicio y versión de desarrollo |
| `app/paneles.py` | Nuevo: vistas y carga del resumen agregado |
| `app/templates/base.html` | Modificado: estructura visual, navegación y recursos |
| `app/templates/index.html` | Modificado: inicio con estadísticas reales de la cuenta |
| `app/templates/login.html` | Modificado: acceso y registro con diseño dividido |
| `app/templates/analizar.html` | Modificado: colores claros y aviso del perfil histórico |
| `app/templates/resultado.html` | Modificado: estilo y explicación de probabilidades |
| `app/templates/historial.html` | Modificado: estilo y etiqueta de probabilidad asignada |
| `app/templates/paneles.html` | Nuevo: exploración y evaluación |
| `app/static/app_v3.css` | Nuevo: estilos del diseño aprobado |
| `app/static/shell_v3.js` | Nuevo: controles de navegación móvil y foco |
| `app/static/paneles_v3.js` | Nuevo: filtros, pestañas, gráficos y matriz |
| `generar_paneles_2026.py` | Nuevo: valida fuentes y genera estadísticas agregadas |
| `tests/test_paneles_v3.py` | Nuevo: ocho pruebas de integración |
| `docs/FASE3_PANELES_Y_DISENO.md` | Nuevo: estas instrucciones |

No se reemplazan los scripts ML, modelos entrenados, datos originales, base de
datos ni archivos de autenticación. El ZIP no contiene datos privados, modelos
simulados para producción ni dependencias instaladas en el entorno de verificación.

## Instalación en la PC

1. Detener Uvicorn con Ctrl+C si se encuentra ejecutándose.
2. Extraer el ZIP y copiar el contenido dentro de la raíz del proyecto.
   Conservar las carpetas `app`, `tests` y `docs`, aceptando reemplazar únicamente
   los archivos de la tabla anterior. El commit `7a3e0e3` conserva el estado previo.
3. Mantener activo el entorno virtual con las dependencias existentes.
4. Ejecutar las pruebas nuevas:

```powershell
python -m unittest discover -s .\tests -p test_paneles_v3.py -v
```

El resultado esperado es ocho pruebas y `OK`. Se usan una base SQLite en memoria
y dobles de los modelos exclusivamente durante las pruebas. No se abre la base
de datos del usuario ni se deserializan los modelos originales en esas pruebas.
Puede aparecer una advertencia sobre `datetime.utcnow()` del modelo de base de
datos original; su actualización corresponde a la revisión de persistencia posterior.

5. Si las pruebas pasan, generar el resumen a partir de los resultados reales:

```powershell
$prep2026 = ".\experiments\v3_2026\preparacion_20261205T031124Z_e3268d32"
$sel2026 = ".\experiments\v3_2026\seleccion_20261205T035005Z_8b66ad22"
python .\generar_paneles_2026.py --prepared $prep2026 --selection $sel2026
```

El resumen se guarda en `app/data/paneles_2026.json`. Solo contiene estadísticas
agregadas, resultados y procedencia; no contiene App_ID, nombres de apps individuales,
usuarios ni predicciones personales. Se puede conservar en el siguiente commit una
vez verificado. No hace falta copiar manualmente los CSV dentro de la aplicación.

El generador comprueba el SHA256 del CSV preparado frente a la selección, las fuentes,
el protocolo aplicado, los candidatos, las particiones y los IDs de la reserva.
Recalcula desde las predicciones exportadas las métricas finales, referencias,
matriz, reporte por clase, errores por tramo y intervalos de probabilidad.
Verifica también los agregados de las cinco permutaciones exportadas.
No ejecuta fit, predict ni una nueva búsqueda. No necesita cargar los joblib;
solo calcula sus hashes para comprobar la identidad.

La generación actualiza únicamente el JSON de paneles. Conserva las métricas y
el registro de evaluación final. Si falta algún experimento o no coincide su
integridad, revisar el mensaje sin volver a entrenar para resolverlo.

6. Iniciar el sistema como siempre:

```powershell
python -m uvicorn app.main:app --reload
```

Abrir:

- http://127.0.0.1:8000/ — inicio con el nuevo diseño.
- http://127.0.0.1:8000/login — acceso y registro.
- http://127.0.0.1:8000/datos — exploración 2026.
- http://127.0.0.1:8000/evaluacion — evaluación y comparaciones.

Si se muestran estilos anteriores, actualizar la página con Ctrl+F5.

## Pruebas y límites de la verificación

Se comprobaron los archivos generados contra la cohorte de 11072 apps y los
resultados finales recibidos. El CSV de Windows se reconstruyó cambiando solo
LF a CRLF; su SHA256 coincidió exactamente con el del entrenamiento.
Los resultados se mantuvieron idénticos a las métricas finales auditadas.

Las ocho pruebas nuevas cubren conteos y ausencia de identidades en agregados;
rechazo de alteraciones; separación de evidencias; estado sin datos; escape de
contenido HTML; privacidad del inicio/historial; conexión del formulario a la
predicción original; y campos/acciones de login y registro.
La lógica del servidor de predicción, login, registro, historial y PDF se comparó
estructuralmente con la original: la función de navegación modificada fue `home`.
Los cinco scripts originales de preparación/entrenamiento/evaluación no se modificaron.

La suite completa de 49 pruebas pasó en el entorno de verificación. Se comprobó
la sintaxis de los dos JavaScript con Node. Las pruebas de predicción de integración
usaron dobles, no modelos originales deserializados bajo otra versión de sklearn.

La revisión visual e interactiva en un navegador no pudo completarse porque la
conexión disponible no tenía acceso al servidor de esta copia. No se afirma haber
verificado todavía los gráficos, navegación móvil o apariencia final en pantalla.
Estos puntos requieren la prueba siguiente en la PC del usuario.

## Comprobaciones funcionales en Windows

- Inicio sin sesión: sin datos de cuentas ajenas ni registros de demostración.
- Login y registro: formularios reales, con las acciones originales.
- Inicio con sesión: total, promedio y últimos análisis correspondientes a esa cuenta.
- Formulario histórico: completar una predicción y comprobar resultado, historial y PDF.
- Datos: total 11072; ratings observados 7870; sin rating válido 3202.
- Seleccionar EDUCATION u otra categoría: cambiar conteos, histogramas y monetización.
- Evaluación final: MAE 0.3452, R² 0.0410, F1 Macro 0.4838 y accuracy 51.78%.
- Matriz: cambiar entre conteos y porcentajes por fila.
- Pestañas: selección CV y resultados históricos separados de la reserva final.
- Pantalla pequeña: abrir/cerrar menú; navegar entre paneles y comprobar tablas desplazables.

Bootstrap, iconos, fuentes y Chart.js usan CDN, como en la interfaz anterior.
Chart.js se fija en 4.4.9. Si no carga, los paneles avisan y conservan sus tablas;
la interacción de pestañas de registro de Bootstrap requiere cargar su JavaScript.
No se declara soporte sin conexión en esta entrega.

## Qué permanece pendiente

- Confirmación visual y funcional en la PC antes del commit de Fase 3.
- Fase 4: integrar candidatos 2026, seis entradas, comparador, recomendaciones,
  identificación del perfil en historial y adaptación de PDF.
- Fase 5: revisar acceso a reportes por propietario, secreto de sesiones,
  validaciones completas y persistencia. El cambio de apariencia no resuelve esas tareas.
- Fase 6: documentación general, informe, PPT, demostración y publicación posterior.

No hacer push ni modificar los candidatos a partir de los gráficos de esta reserva.

Referencias de implementación:
- https://fastapi.tiangolo.com/tutorial/bigger-applications/
- https://fastapi.tiangolo.com/advanced/templates/
- https://www.chartjs.org/docs/latest/developers/updates.html
