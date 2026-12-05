"""Inferencia con candidatos congelados 2026 y verificación de su identidad."""
from functools import lru_cache
import hashlib
import importlib
import json
import math
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['Category','Content Rating','Type','Price','Ad_Supported','In_App_Purchases']
LABELS = ['Baja','Media','Alta']
LIMITACIONES = (
    'Estimación exploratoria sobre apps publicadas de la cohorte USD 2026. No garantiza resultados de un nuevo lanzamiento.',
    'El rating tiene capacidad explicativa limitada y puede sobreestimar apps con calificaciones bajas.',
    'Las probabilidades están sin calibrar; no representan probabilidad de éxito comercial.',
)


class ModeloNoDisponible(ValueError):
    pass


def sha256(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def versiones():
    return {'python':platform.python_version(),'sklearn':sklearn.__version__,'pandas':pd.__version__,
            'numpy':np.__version__,'joblib':joblib.__version__}


def verificar_versiones(expected):
    actual = versiones()
    for name in ['catboost','xgboost']:
        if name in expected:
            actual[name] = importlib.import_module(name).__version__
    for name, value in expected.items():
        current = actual.get(name,'')
        equal = current.split('.')[:2] == value.split('.')[:2] if name=='python' else current==value
        if not equal:
            raise ModeloNoDisponible(f'Versión incompatible de {name}: se requiere {value}.')


def archivo_artefacto(root, relative):
    parent=Path(root).resolve()/'models'/'v3_2026'
    path=(parent/relative).resolve()
    if not path.is_relative_to(parent.resolve()) or path==parent.resolve():
        raise ModeloNoDisponible('Ruta de artefacto inválida.')
    return path


@lru_cache(maxsize=2)
def _cargar(config_path, signature):
    try:
        info=json.loads(Path(config_path).read_text(encoding='utf-8'))
        if info.get('schema_version')!=1 or info['perfil']!='2026_usd_6_entradas' or info['features']!=FEATURES:
            raise ModeloNoDisponible('Perfil o entradas incompatibles.')
        verificar_versiones(info['versiones'])
        root=Path(config_path).parents[2]
        models={}
        for task in ['regresion','clasificacion']:
            spec=info['modelos'][task];path=archivo_artefacto(root,spec['archivo'])
            if sha256(path)!=spec['sha256']:
                raise ModeloNoDisponible('La identidad de un candidato cambió.')
            model=joblib.load(path)
            if list(model.feature_names_in_)!=FEATURES:
                raise ModeloNoDisponible('Columnas del pipeline incompatibles.')
            core=model.named_steps['model']
            if type(core).__name__!=spec['algoritmo'] or core.get_params(deep=False)!=spec['parametros']:
                raise ModeloNoDisponible('Algoritmo o parámetros incompatibles.')
            if task=='clasificacion' and set(model.classes_)!=set(LABELS):
                raise ModeloNoDisponible('Clases del pipeline incompatibles.')
            models[task]=model
        return info,models
    except ModeloNoDisponible:
        raise
    except Exception as exc:
        raise ModeloNoDisponible('El perfil 2026 no está disponible o está incompleto.') from exc


def cargar(root=None):
    root=Path(root) if root is not None else ROOT
    config=root/'models'/'v3_2026'/'activo.json'
    try:
        info=json.loads(config.read_text(encoding='utf-8'))
        paths=[config]+[archivo_artefacto(root,info['modelos'][t]['archivo']) for t in ['regresion','clasificacion']]
        signature=tuple((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in paths)
        return _cargar(str(config.resolve()),signature)
    except ModeloNoDisponible:
        raise
    except Exception as exc:
        raise ModeloNoDisponible('Primero se debe activar el perfil 2026 de esta instalación.') from exc


def disponible():
    try:
        cargar();return True
    except ModeloNoDisponible:
        return False


def validar_entrada(values, info):
    name=str(values.get('app_name','')).strip()
    if not name or len(name)>100 or any(ord(c)<32 for c in name):
        raise ValueError('El nombre debe tener de 1 a 100 caracteres y no incluir controles.')
    for field, key in [('category','categories'),('content_rating','content_ratings'),('app_type','types')]:
        if values.get(field) not in info['opciones'][key]:
            raise ValueError('Selecciona una opción válida para categoría, contenido y tipo.')
    try:
        if isinstance(values.get('price'),bool):raise ValueError()
        price=float(values['price'])
    except (TypeError,ValueError,KeyError):
        raise ValueError('El precio debe ser un número válido.') from None
    maximum=info['opciones']['price_max']
    if not math.isfinite(price) or price<0 or price>maximum:
        raise ValueError(f'El precio debe estar entre 0 y {maximum:.2f} USD, rango observado en desarrollo.')
    if (values['app_type']=='Free' and price!=0) or (values['app_type']=='Paid' and price<=0):
        raise ValueError('Una app gratuita debe costar 0; una app de pago debe tener precio positivo.')
    flags={}
    for key in ['ad_supported','in_app_purchases']:
        value=values.get(key)
        if type(value) not in [str,int] or str(value) not in ['0','1']:
            raise ValueError('Publicidad y compras deben indicar Sí o No.')
        flags[key]=int(value)
    return {'app_name':name,'category':values['category'],'content_rating':values['content_rating'],
            'app_type':values['app_type'],'price':price,**flags}


def predecir(values, root=None):
    info,models=cargar(root)
    values=validar_entrada(values,info)
    X=pd.DataFrame([{'Category':values['category'],'Content Rating':values['content_rating'],
        'Type':values['app_type'],'Price':values['price'],'Ad_Supported':values['ad_supported'],
        'In_App_Purchases':values['in_app_purchases']}],columns=FEATURES)
    raw=float(models['regresion'].predict(X)[0])
    label=str(models['clasificacion'].predict(X)[0])
    classes=list(models['clasificacion'].classes_)
    probabilities=np.asarray(models['clasificacion'].predict_proba(X),dtype=float)[0]
    if (not math.isfinite(raw) or label not in LABELS or not np.isfinite(probabilities).all()
            or (probabilities<0).any() or (probabilities>1).any() or not np.isclose(probabilities.sum(),1)):
        raise ModeloNoDisponible('El modelo devolvió una salida inválida.')
    probs={name:float(probabilities[classes.index(name)]) for name in LABELS}
    warnings=[]
    field_labels={'category':'categoría','content_rating':'clasificación de contenido','app_type':'distribución'}
    task_labels={'regresion':'calificación','clasificacion':'popularidad'}
    for task,model in models.items():
        encoder=model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder']
        for index,key in enumerate(['category','content_rating','app_type']):
            if values[key] not in encoder.categories_[index]:
                warnings.append(f'La opción de {field_labels[key]} no estuvo representada al entrenar el modelo de {task_labels[task]}.')
    return {'inputs':values,'rating_raw':raw,'rating':float(np.clip(raw,1,5)),
        'popularidad':label,'probabilidades':probs,'prob_asignada':probs[label],
        'advertencias':warnings,'modelo':{'perfil':info['perfil'],'protocolo_sha256':info['protocolo_sha256'],
            'versiones':info['versiones'],'features':FEATURES,
            'nombres':{t:s['nombre'] for t,s in info['modelos'].items()},
            'artefactos_sha256':{t:s['sha256'] for t,s in info['modelos'].items()},
            'metricas_finales':info['metricas_finales']},'limitaciones':list(LIMITACIONES)}
