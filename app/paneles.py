"""Vistas de análisis agregado; sin carga de modelos ni lectura de historiales ajenos."""
from functools import lru_cache
import json
from pathlib import Path

from fastapi import APIRouter, Depends, Request

from app.auth import get_current_user_optional
from app.database import get_db

DATA_FILE = Path(__file__).resolve().parent / 'data' / 'paneles_2026.json'


@lru_cache(maxsize=2)
def _leer(path, modified, size):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version') != 1 or data['dataset']['perfil'] != '2026_usd_6_entradas':
        raise ValueError('Formato de datos de paneles incompatible.')
    return data


def cargar_paneles():
    stat = DATA_FILE.stat()
    return _leer(str(DATA_FILE), stat.st_mtime_ns, stat.st_size)


def crear_router(templates):
    router = APIRouter(tags=['Paneles'])

    def respuesta(request, db, vista):
        try:
            data, missing = cargar_paneles(), False
        except (OSError, ValueError, KeyError, TypeError):
            data, missing = None, True
        return templates.TemplateResponse(request=request, name='paneles.html',
            context={'user': get_current_user_optional(request, db), 'vista': vista,
                     'paneles': data, 'sin_datos': missing})

    @router.get('/datos')
    def datos(request: Request, db=Depends(get_db)):
        return respuesta(request, db, 'datos')

    @router.get('/evaluacion')
    def evaluacion(request: Request, db=Depends(get_db)):
        return respuesta(request, db, 'evaluacion')

    return router
