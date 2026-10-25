import json

def generar_sugerencias(category: str, app_type: str, price: float, size_mb: float, min_android_ver: float) -> list:
    sugerencias = []

    # 1. Estrategia de Precio
    if app_type == "Paid" and price > 4.99:
        sugerencias.append({
            "tipo": "warning",
            "titulo": "Estrategia de Precio Elevada",
            "mensaje": f"El precio de ${price:.2f} frena la adopción inicial. Considera un modelo Freemium o fijar un precio inicial de $0.99 - $2.99."
        })
    elif app_type == "Free":
        sugerencias.append({
            "tipo": "success",
            "titulo": "Modelo Freemium / Gratuito Óptimo",
            "mensaje": "La distribución gratuita elimina barreras de entrada y maximiza el potencial de descargas masivas."
        })

    # 2. Peso de la Aplicación
    if size_mb > 100.0 and category not in ["GAME"]:
        sugerencias.append({
            "tipo": "warning",
            "titulo": "Optimización de Peso Requerida",
            "mensaje": f"Un tamaño de {size_mb} MB genera fricción de descarga fuera de la categoría de juegos. Considera usar Android App Bundles (AAB) para bajar de 50 MB."
        })
    elif size_mb <= 35.0:
        sugerencias.append({
            "tipo": "info",
            "titulo": "Tamaño Ligero y Eficiente",
            "mensaje": "El peso reducido favorece las descargas inmediatas sobre conexiones de datos móviles."
        })

    # 3. Compatibilidad con Android
    if min_android_ver >= 8.0:
        sugerencias.append({
            "tipo": "info",
            "titulo": "Ajuste de Compatibilidad SDK",
            "mensaje": f"Exigir Android {min_android_ver}+ restringe el acceso en teléfonos de gamas de entrada. Evalúa ofrecer soporte desde Android 5.0 (Lollipop)."
        })

    return sugerencias