from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
import io
import json

def generar_pdf_analisis(prediccion) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    story = []
    styles = getSampleStyleSheet()

    # Estilos personalizados
    style_title = ParagraphStyle('DocTitle', parent=styles['Heading1'], fontSize=20, textColor=colors.HexColor('#0284c7'), spaceAfter=12)
    style_heading = ParagraphStyle('SectionHeading', parent=styles['Heading2'], fontSize=13, textColor=colors.HexColor('#0f172a'), spaceBefore=10, spaceAfter=8)
    style_body = ParagraphStyle('BodyTextCustom', parent=styles['Normal'], fontSize=10, leading=14, textColor=colors.HexColor('#334155'))

    # Encabezado
    story.append(Paragraph(f"Informe Predictivo: {prediccion.app_name}", style_title))
    story.append(Paragraph(f"<b>Fecha de Evaluación:</b> {prediccion.created_at.strftime('%Y-%m-%d %H:%M')}", style_body))
    story.append(Spacer(1, 15))

    # Tabla de Especificaciones Tectónicas
    data_specs = [
        ["Categoría", prediccion.category, "Género", prediccion.genre],
        ["Tipo", prediccion.app_type, "Precio", f"${prediccion.price:.2f}"],
        ["Tamaño", f"{prediccion.size_mb} MB", "Android Mínimo", f"{prediccion.min_android_ver}+"]
    ]
    t_specs = Table(data_specs, colWidths=[100, 160, 100, 160])
    t_specs.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#1e293b')),
    ]))
    story.append(t_specs)
    story.append(Spacer(1, 15))

    # Resultados de los Modelos de IA
    story.append(Paragraph("Resultados de la Inferencia Dual", style_heading))
    data_results = [
        ["Métrica Evaluada", "Resultado de la IA", "Interpretación"],
        ["Rating Esperado (Modelo 1)", f"{prediccion.rating_pred} / 5.0", "Calificación estimada por Gradient Boosting"],
        ["Potencial Popularidad (Modelo 2)", f"{prediccion.popularity_pred.upper()} ({prediccion.confidence}%)", "Tramo de descargas estimadas en Google Play"]
    ]
    t_results = Table(data_results, colWidths=[160, 140, 220])
    t_results.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0284c7')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
    ]))
    story.append(t_results)
    story.append(Spacer(1, 15))

    # Sugerencias Prescriptivas
    if prediccion.suggestions_json:
        sugerencias = json.loads(prediccion.suggestions_json)
        story.append(Paragraph("Sugerencias de Optimización para el Lanzamiento", style_heading))
        for sug in sugerencias:
            story.append(Paragraph(f"• <b>{sug['titulo']}:</b> {sug['mensaje']}", style_body))
            story.append(Spacer(1, 4))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()