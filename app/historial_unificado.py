"""Lectura de ambos historiales sin cambiar la tabla histórica."""
from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app.models_db import PredictionHistory, Prediction2026


def fecha_lima(value):
    if value is None:return '—'
    if value.tzinfo is None:value=value.replace(tzinfo=timezone.utc)
    return value.astimezone(ZoneInfo('America/Lima')).strftime('%Y-%m-%d %H:%M')


def normalizar(record, modern=False):
    return SimpleNamespace(id=record.id,app_name=record.app_name,category=record.category,
        app_type=record.app_type,price=record.price,rating_pred=record.rating_pred,
        popularity_pred=record.popularity_pred,confidence=record.confidence,created_at=record.created_at,
        fecha_local=fecha_lima(record.created_at),perfil='2026' if modern else '2018',
        detalle_url=f'/resultado-2026/{record.id}' if modern else None,
        pdf_url=f'/descargar-reporte-2026/{record.id}' if modern else f'/descargar-reporte/{record.id}')


def registros_usuario(db,user_id,limit=None):
    result=[]
    for model,modern in [(PredictionHistory,False),(Prediction2026,True)]:
        query=db.query(model).filter(model.user_id==user_id).order_by(model.created_at.desc(),model.id.desc())
        if limit is not None:query=query.limit(limit)
        result.extend(normalizar(row,modern) for row in query.all())
    result.sort(key=lambda x:(x.created_at or datetime.min,x.perfil,x.id),reverse=True)
    return result[:limit] if limit is not None else result
