"""Reportes con entradas reales, perfil, probabilidades y limitaciones."""
from html import escape
import io
import json
from pathlib import Path

import reportlab

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from app.historial_unificado import fecha_lima
from app.predictor_2026 import LIMITACIONES, LABELS

font_dir=Path(reportlab.__file__).resolve().parent/'fonts'
FONT_REGULAR,FONT_BOLD='Helvetica','Helvetica-Bold'
if (font_dir/'Vera.ttf').is_file() and (font_dir/'VeraBd.ttf').is_file():
    pdfmetrics.registerFont(TTFont('AppVera',str(font_dir/'Vera.ttf')))
    pdfmetrics.registerFont(TTFont('AppVera-Bold',str(font_dir/'VeraBd.ttf')))
    pdfmetrics.registerFontFamily('AppVera',normal='AppVera',bold='AppVera-Bold',italic='AppVera',boldItalic='AppVera-Bold')
    FONT_REGULAR,FONT_BOLD='AppVera','AppVera-Bold'


def _documento(sections):
    buffer=io.BytesIO();doc=SimpleDocTemplate(buffer,pagesize=letter,rightMargin=36,leftMargin=36,topMargin=38,bottomMargin=42)
    styles=getSampleStyleSheet()
    body=ParagraphStyle('BodyApp',parent=styles['Normal'],fontName=FONT_REGULAR,fontSize=9.5,leading=13,textColor=colors.HexColor('#334155'))
    title=ParagraphStyle('TitleApp',parent=styles['Heading1'],fontName=FONT_BOLD,fontSize=19,leading=23,textColor=colors.HexColor('#2563eb'),spaceAfter=12)
    heading=ParagraphStyle('HeadApp',parent=styles['Heading2'],fontName=FONT_BOLD,fontSize=12,keepWithNext=True,spaceBefore=12,spaceAfter=7,textColor=colors.HexColor('#0f172a'))
    story=[]
    def para(value,style=body):return Paragraph(escape(str(value)),style)
    for index,section in enumerate(sections):
        if index:story.append(PageBreak())
        story += [para(section['title'],title),para(section['subtitle']),Spacer(1,12)]
        for header,rows in section['tables']:
            story.append(para(header,heading))
            table=Table([[para(k),para(v)] for k,v in rows],colWidths=[155,385],hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(0,-1),colors.HexColor('#eff6ff')),
                ('GRID',(0,0),(-1,-1),.4,colors.HexColor('#e2e8f0')),('VALIGN',(0,0),(-1,-1),'TOP'),
                ('LEFTPADDING',(0,0),(-1,-1),9),('RIGHTPADDING',(0,0),(-1,-1),9),
                ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
            story.append(table)
        for header,lines in section['text']:
            story.append(para(header,heading))
            for line in lines:story += [para(line),Spacer(1,5)]
    def footer(canvas,document):
        canvas.saveState();canvas.setFont(FONT_REGULAR,8);canvas.setFillColor(colors.HexColor('#64748b'))
        canvas.drawString(36,24,'AppPredict AI | Proyecto academico | Universidad de Huanuco')
        canvas.drawRightString(576,24,str(document.page));canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return buffer.getvalue()


def generar_pdf_2026(resultados):
    sections=[]
    if len(resultados)==2:
        a,b=resultados
        sections.append({'title':'Comparación exploratoria de escenarios',
            'subtitle':'Perfil 2026. Ambos escenarios se estimaron con el mismo protocolo y modelos.',
            'tables':[('Cambios en la estimación',[
                ('Escenario A',a['inputs']['app_name']),('Escenario B',b['inputs']['app_name']),
                ('Rating A / B',f"{a['rating']:.4f} / {b['rating']:.4f}"),
                ('Diferencia B menos A',f"{b['rating']-a['rating']:+.4f} estrellas"),
                ('Popularidad A / B',a['popularidad']+' / '+b['popularidad'])])],
            'text':[('Interpretación',['Una diferencia entre estimaciones no demuestra mejora real o significativa. Los cambios no deben interpretarse como efectos causales.',*LIMITACIONES])]})
    for result in resultados:
        x=result['inputs'];model=result['modelo']
        rows=[('Categoría',x['category']),('Clasificación de contenido',x['content_rating']),
            ('Distribución','Gratuita' if x['app_type']=='Free' else 'De pago'),('Precio',f"{x['price']:.2f} USD"),
            ('Publicidad','Sí' if x['ad_supported'] else 'No'),('Compras integradas','Sí' if x['in_app_purchases'] else 'No')]
        outcome=[('Rating estimado',f"{result['rating']:.4f} / 5 estrellas"),('Popularidad estimada',result['popularidad']),
            ('Probabilidad asignada',f"{result['prob_asignada']*100:.2f}% (sin calibrar)")]
        outcome += [('Probabilidad '+label,f"{result['probabilidades'][label]*100:.2f}%") for label in LABELS]
        metric=model.get('metricas_finales',{})
        evidence=[('Perfil','Cohorte USD 2026; seis entradas'),('Modelo rating',model['nombres']['regresion']),
            ('Modelo popularidad',model['nombres']['clasificacion']),('Protocolo',model['protocolo_sha256'])]
        if metric:
            evidence += [('MAE / R2 final del rating',f"{metric['regresion']['MAE']:.4f} / {metric['regresion']['R2']:.4f}"),
                ('F1 Macro / Accuracy final',f"{metric['clasificacion']['F1_Macro']:.4f} / {metric['clasificacion']['Accuracy']*100:.2f}%")]
        suggestions=[s['titulo']+': '+s['mensaje'] for s in result.get('sugerencias',[])]
        sections.append({'title':'Estimación: '+x['app_name'],
            'subtitle':'Perfil 2026 | '+('Fecha registrada (Lima): '+result['fecha_local'] if result.get('fecha_local') else 'Resultado generado para esta solicitud.'),
            'tables':[('Características de la app',rows),('Estimaciones y probabilidades',outcome),('Evidencia del modelo',evidence)],
            'text':[('Orientaciones',suggestions),('Limitaciones',list(LIMITACIONES)+result.get('advertencias',[]))]})
    return _documento(sections)


def generar_pdf_analisis(prediccion):
    x=prediccion
    suggestions=json.loads(x.suggestions_json) if x.suggestions_json else []
    return _documento([{'title':'Informe histórico: '+x.app_name,
        'subtitle':'Perfil 2018 | Fecha registrada (Lima): '+fecha_lima(x.created_at),
        'tables':[('Características originales',[
            ('Categoría',x.category),('Género',x.genre),('Contenido',x.content_rating),
            ('Tipo / Precio',f'{x.app_type} / {x.price:.2f} USD'),('Tamaño',f'{x.size_mb} MB'),('Android mínimo',f'{x.min_android_ver}+')]),
            ('Resultados guardados', [('Rating estimado',f'{x.rating_pred:.2f} / 5'),('Popularidad',x.popularity_pred),
                ('Probabilidad asignada registrada',f'{x.confidence:.1f}%'),('Modelos','Gradient Boosting v2; siete entradas')])],
        'text':[('Orientaciones históricas',[s['titulo']+': '+s['mensaje'] for s in suggestions]),
            ('Limitaciones',['Datos históricos de 2018. Evaluación histórica conocida; no prueba independiente de nuevos lanzamientos.',
                'La probabilidad registrada no está calibrada y no equivale a probabilidad de éxito comercial.',
                'Las sugerencias históricas proceden de reglas; no demuestran efectos causales.'])]}])
