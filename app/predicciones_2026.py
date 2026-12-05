"""Formulario moderno, comparación y reportes con persistencia por propietario."""
import json
import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from app.auth import get_current_user_optional
from app.database import get_db
from app.historial_unificado import fecha_lima
from app.models_db import Prediction2026
from app.pdf_generator import generar_pdf_2026
from app import predictor_2026 as predictor
from app.recommender import sugerencias_2026

LOGGER=logging.getLogger(__name__)
FIELDS=['app_name','category','content_rating','app_type','price','ad_supported','in_app_purchases']


def campos(form,suffix=''):
    values={}
    for key in FIELDS:
        field=key+suffix
        if len(form.getlist(field))!=1:
            raise ValueError('Completa una sola respuesta para cada característica de la aplicación.')
        values[key]=form.get(field)
    return values


def estimar(values):
    result=predictor.predecir(values)
    result['sugerencias']=sugerencias_2026(result['inputs'],result['probabilidades'],result['advertencias'])
    return result


def guardar_resultados(db,user,resultados):
    if user is None:return
    comparison=str(uuid4()) if len(resultados)==2 else None
    records=[]
    try:
        for result in resultados:
            x=result['inputs']
            record=Prediction2026(user_id=user.id,app_name=x['app_name'],category=x['category'],
                content_rating=x['content_rating'],app_type=x['app_type'],price=x['price'],
                ad_supported=x['ad_supported'],in_app_purchases=x['in_app_purchases'],
                rating_pred=result['rating'],rating_raw=result['rating_raw'],popularity_pred=result['popularidad'],
                confidence=result['prob_asignada']*100,probabilities_json=json.dumps(result['probabilidades']),
                suggestions_json=json.dumps(result['sugerencias'],ensure_ascii=False),
                model_snapshot_json=json.dumps(result['modelo'],ensure_ascii=False),comparison_id=comparison)
            db.add(record);records.append(record)
        db.commit()
        for record,result in zip(records,resultados):
            db.refresh(record);result['registro_id']=record.id;result['comparison_id']=comparison
            result['fecha_local']=fecha_lima(record.created_at)
    except Exception:
        db.rollback();raise


def desde_registro(record):
    return {'inputs':{'app_name':record.app_name,'category':record.category,'content_rating':record.content_rating,
        'app_type':record.app_type,'price':record.price,'ad_supported':record.ad_supported,'in_app_purchases':record.in_app_purchases},
        'rating':record.rating_pred,'rating_raw':record.rating_raw,'popularidad':record.popularity_pred,
        'prob_asignada':record.confidence/100,'probabilidades':json.loads(record.probabilities_json),
        'sugerencias':json.loads(record.suggestions_json),'modelo':json.loads(record.model_snapshot_json),
        'limitaciones':list(predictor.LIMITACIONES),'advertencias':[],
        'registro_id':record.id,'comparison_id':record.comparison_id,'fecha_local':fecha_lima(record.created_at)}


def registro_propio(db,user,record_id):
    if user is None:raise HTTPException(404,'Reporte no encontrado.')
    record=db.query(Prediction2026).filter(Prediction2026.id==record_id,Prediction2026.user_id==user.id).first()
    if record is None:raise HTTPException(404,'Reporte no encontrado.')
    return record


def pdf_response(results,filename='Reporte_AppPredict_2026.pdf'):
    return Response(generar_pdf_2026(results),media_type='application/pdf',headers={
        'Content-Disposition':f'attachment; filename="{filename}"','Cache-Control':'private, no-store'})


def crear_router(templates):
    router=APIRouter(tags=['Predicciones 2026'])

    def formulario(request,db,compare=False,error=None,values=None,status_code=200):
        user=get_current_user_optional(request,db)
        try:info,_=predictor.cargar()
        except predictor.ModeloNoDisponible:
            info=None
        default={'app_name':'','category':'EDUCATION','content_rating':'Everyone','app_type':'Free',
            'price':'0.00','ad_supported':'0','in_app_purchases':'0'}
        if info:
            for key,choices in [('category','categories'),('content_rating','content_ratings')]:
                if default[key] not in info['opciones'][choices]:default[key]=info['opciones'][choices][0]
        if values is None:
            values=[dict(default),dict(default)]
            if compare:
                values[0]['app_name']='Escenario A';values[1]['app_name']='Escenario B'
        return templates.TemplateResponse(request=request,name='formulario_2026.html',status_code=status_code,
            context={'user':user,'comparar':compare,'info':info,'error':error,'valores':values})

    @router.get('/analizar-2026')
    def nueva(request:Request,db=Depends(get_db)):
        return formulario(request,db)

    @router.get('/comparador')
    def comparador(request:Request,db=Depends(get_db)):
        return formulario(request,db,True)

    async def procesar(request,db,compare=False,export=False):
        form=await request.form();raw=[]
        try:
            raw=[campos(form,'_a'),campos(form,'_b')] if compare else [campos(form)]
            # Validar ambos escenarios antes de hacer inferencia o persistir.
            info,_=predictor.cargar()
            for values in raw:predictor.validar_entrada(values,info)
            if export and form.get('protocolo_sha256')!=info['protocolo_sha256']:
                raise HTTPException(409,'El perfil cambió. Vuelve a calcular el escenario antes de exportar.')
            results=[await run_in_threadpool(estimar,values) for values in raw]
            if len(results)==2 and results[0]['modelo']['protocolo_sha256']!=results[1]['modelo']['protocolo_sha256']:
                raise HTTPException(409,'El perfil cambió entre escenarios. Repite la comparación.')
            if export and any(r['modelo']['protocolo_sha256']!=form.get('protocolo_sha256') for r in results):
                raise HTTPException(409,'El perfil cambió. Repite la estimación antes de exportar.')
            if export:return pdf_response(results)
            user=get_current_user_optional(request,db)
            guardar_resultados(db,user,results)
            return templates.TemplateResponse(request=request,name='resultado_2026.html',
                context={'user':user,'resultados':results,'comparar':compare,'labels':predictor.LABELS})
        except predictor.ModeloNoDisponible:
            LOGGER.exception('Perfil 2026 no disponible')
            return formulario(request,db,compare,'El perfil 2026 no está disponible. Revisa su activación.',raw or None,503)
        except ValueError as exc:
            return formulario(request,db,compare,str(exc),raw or None,422)

    @router.post('/predecir-2026')
    async def predecir(request:Request,db=Depends(get_db)):
        return await procesar(request,db)

    @router.post('/comparar')
    async def comparar(request:Request,db=Depends(get_db)):
        return await procesar(request,db,True)

    @router.post('/exportar-2026')
    async def exportar(request:Request,db=Depends(get_db)):
        return await procesar(request,db,False,True)

    @router.post('/exportar-comparacion')
    async def exportar_comparacion(request:Request,db=Depends(get_db)):
        return await procesar(request,db,True,True)

    @router.get('/resultado-2026/{record_id}')
    def resultado(request:Request,record_id:int,db=Depends(get_db)):
        user=get_current_user_optional(request,db);record=registro_propio(db,user,record_id)
        return templates.TemplateResponse(request=request,name='resultado_2026.html',
            context={'user':user,'resultados':[desde_registro(record)],'comparar':False,'labels':predictor.LABELS})

    @router.get('/descargar-reporte-2026/{record_id}')
    def reporte(request:Request,record_id:int,db=Depends(get_db)):
        user=get_current_user_optional(request,db);record=registro_propio(db,user,record_id)
        return pdf_response([desde_registro(record)],f'Reporte_2026_{record.id}.pdf')

    @router.get('/comparacion-reporte/{comparison_id}')
    def reporte_comparacion(request:Request,comparison_id:str,db=Depends(get_db)):
        user=get_current_user_optional(request,db)
        if user is None:raise HTTPException(404,'Comparación no encontrada.')
        records=db.query(Prediction2026).filter(Prediction2026.comparison_id==comparison_id,
            Prediction2026.user_id==user.id).order_by(Prediction2026.id).all()
        if len(records)!=2:raise HTTPException(404,'Comparación no encontrada.')
        return pdf_response([desde_registro(row) for row in records],'Comparacion_AppPredict_2026.pdf')

    return router
