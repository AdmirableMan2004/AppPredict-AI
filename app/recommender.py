import json

def generar_sugerencias(category: str, app_type: str, price: float, size_mb: float, min_android_ver: float) -> list:
    sugerencias = []

    # 1. Estrategia de Precio
    if app_type == "Paid" and price > 4.99:
        sugerencias.append({
            "tipo": "warning",
            "titulo": "Revisa el precio previsto",
            "mensaje": f"El precio indicado es {price:.2f} USD. Contrasta la disposición a pagar con usuarios y los costos del servicio; el modelo no mide ingresos ni el efecto causal del precio en las descargas."
        })
    elif app_type == "Free":
        sugerencias.append({
            "tipo": "success",
            "titulo": "Distribución gratuita",
            "mensaje": "La descarga no exige pago inicial. Evalúa retención, costos y monetización; este esquema no garantiza una mayor popularidad."
        })

    # 2. Peso de la Aplicación
    if size_mb > 100.0 and category not in ["GAME"]:
        sugerencias.append({
            "tipo": "warning",
            "titulo": "Revisa el tamaño del paquete",
            "mensaje": f"El tamaño indicado es {size_mb} MB. Prueba tiempos de descarga y consumo de datos con tu público; esta regla no estima cambios de popularidad al reducir el tamaño."
        })
    elif size_mb <= 35.0:
        sugerencias.append({
            "tipo": "info",
            "titulo": "Comprueba la experiencia de descarga",
            "mensaje": "Valida tiempos de descarga, recursos y almacenamiento en dispositivos de tu público. La regla histórica de tamaño no demuestra una mejora en instalaciones."
        })

    # 3. Compatibilidad con Android
    if min_android_ver >= 8.0:
        sugerencias.append({
            "tipo": "info",
            "titulo": "Revisa los requisitos de Android",
            "mensaje": f"El requisito mínimo indicado es Android {min_android_ver}+. Evalúa la compatibilidad con los dispositivos de tu público y sus necesidades de seguridad; no se ha calculado una cobertura actual del mercado."
        })

    return sugerencias


def sugerencias_2026(values, probabilities, warnings=()):
    """Orientaciones contextuales; no estiman efectos causales de cambios de diseño."""
    result=[]
    def add(title,message,kind='info'):
        result.append({'tipo':kind,'titulo':title,'mensaje':message})
    if values['app_type']=='Paid':
        add('Valida tu propuesta de valor',f"El precio indicado es {values['price']:.2f} USD. Contrasta la disposición a pagar con usuarios; el modelo no mide ingresos ni rentabilidad.")
    else:
        add('Define una monetización sostenible','La descarga gratuita no garantiza adopción. Evalúa costos, retención y una propuesta de valor clara.')
    if values['ad_supported']:
        add('Revisa la experiencia con publicidad','Prueba la frecuencia y ubicación de anuncios con usuarios. La asociación observada en los datos no demuestra que añadir anuncios mejore las descargas.')
    if values['in_app_purchases']:
        add('Explica las compras integradas','Presenta precios y beneficios con claridad y valida la experiencia de compra. Esta entrada no permite estimar cuánto ingresará la app.')
    add('Revisa las tres probabilidades','La clase elegida resume una distribución entre Baja, Media y Alta. Las probabilidades no están calibradas y no son una garantía de acierto individual.','warning')
    add('Contrasta escenarios con cautela','El comparador muestra cambios de las estimaciones del modelo, no el efecto causal ni una mejora garantizada en el desempeño real.')
    for warning in warnings:add('Representación limitada',warning,'warning')
    return result
