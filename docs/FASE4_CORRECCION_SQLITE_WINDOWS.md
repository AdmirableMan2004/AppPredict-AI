# Corrección del cierre de SQLite en Windows

La activación indicada en la consola terminó correctamente: XGBoost MAE y Extra
Trees quedaron activados, con respaldo de SQLite y conservación de los originales.
El error de la prueba se produjo durante la limpieza de su carpeta temporal.

## Causa y cambio

El contexto `with sqlite3.connect(...)` controla commit/rollback, pero no cierra
la conexión. La entrega anterior dejaba abiertas las conexiones de origen y
destino del respaldo, y algunas conexiones usadas por la prueba. Windows impedía
eliminar el archivo temporal todavía abierto y devolvía WinError 32.

Se añadió `contextlib.closing` para cerrar explícitamente origen y destino,
conservando la transacción del respaldo. La prueba también cierra sus conexiones
de preparación y lectura, y verifica que no se puedan reutilizar después de
activar. Comprueba además el cierre y la conservación de la configuración activa
si se simula un error durante la copia.

No se suprimen errores de limpieza ni se requiere borrar la carpeta Temp a mano.
No cambian los candidatos, datos, predicciones, parámetros ni métricas del proyecto.

## Archivos que reemplazar

Rutas relativas a `C:\Users\PC\Desktop\AppPredict-AI`:

- `activar_modelos_2026.py`
- `tests/test_fase4.py`

Este documento se añade en `docs/FASE4_CORRECCION_SQLITE_WINDOWS.md`.
Aplicar sobre el paquete de Fase 4 ya instalado, conservando la estructura.

## Pasos en la PC

1. Detener Uvicorn con Ctrl+C.
2. Copiar el contenido del ZIP de corrección en la raíz del proyecto y reemplazar
   los dos archivos indicados.
3. Con venv activo:

```powershell
python -m unittest discover -s .\tests -p test_fase4.py -v
```

Resultado esperado: 14 pruebas y OK. La activación real ya se realizó; no hace
falta repetirla para aplicar este cambio de cierre de conexiones.

4. Si las pruebas pasan:

```powershell
python -m uvicorn app.main:app --reload
```

Iniciar sesión y probar Nueva predicción 2026, historial y descarga del PDF.
Después de confirmar ese flujo se puede avanzar con la presentación.

## Verificación realizada

Las 14 pruebas pasaron en Linux con las versiones coincidentes de las dependencias
de Machine Learning. Se verificaron cierre normal, cierre tras error de copia,
contenido del respaldo y conservación de los modelos y configuración.
Al sustituir el cierre por un contexto que no cierra, la comprobación detectó la
conexión abierta: la regresión se detecta también en Linux, donde borrar un archivo
abierto puede no generar el mismo error de Windows.
La repetición de las pruebas en la PC con Windows queda pendiente.

Referencia oficial:
https://docs.python.org/3.12/library/sqlite3.html#how-to-use-the-connection-context-manager
