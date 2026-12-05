"""Activar copias verificadas de los candidatos, conservando los modelos originales."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3

import evaluar_2026 as evaluacion
from generar_paneles_2026 import comprobar_fuentes
from app.predictor_2026 import FEATURES, cargar, sha256

ROOT=Path(__file__).resolve().parent


def guardar(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def activar(selection, prepared, protocol, root=None):
    root=Path(root) if root is not None else ROOT
    selection,prepared=Path(selection),Path(prepared)
    df,manifest,scores,frozen,versions=evaluacion.validar(selection,prepared,Path(protocol))
    # Cargar para comprobar esquema; no volver a entrenar o medir holdout.
    evaluacion.cargar_modelos(selection,scores)
    comprobar_fuentes(prepared,selection)
    final_dir=selection/'evaluacion_final_2026'
    final=json.loads((final_dir/'metricas_finales.json').read_text(encoding='utf-8'))
    completed=json.loads((final_dir/'evaluacion.json').read_text(encoding='utf-8'))
    digest=evaluacion.huella(frozen)
    if (completed.get('estado')!='completado' or final.get('evaluacion')!='holdout_interno_final'
            or final.get('protocolo_sha256')!=digest or completed.get('protocolo_sha256')!=digest):
        raise ValueError('Falta una evaluación final del protocolo seleccionado.')
    for task in ['regresion','clasificacion']:
        if completed['candidatos_sha256'][task]!=scores['tareas'][task]['artefacto_sha256']:
            raise ValueError('Candidato distinto al evaluado.')
    base=root/'models';base.mkdir(parents=True,exist_ok=True)
    originals={p.name:sha256(p) for p in base.iterdir() if p.is_file()}
    modern=base/'v3_2026';modern.mkdir(exist_ok=True)
    version='congelado_'+digest[:16];dest=modern/version;dest.mkdir(exist_ok=True)
    models={}
    for task,info in scores['tareas'].items():
        target=dest/info['artefacto']
        if target.exists() and sha256(target)!=info['artefacto_sha256']:
            raise ValueError('Una copia existente tiene una identidad distinta; no se sobrescribirá.')
        if not target.exists():shutil.copyfile(selection/info['artefacto'],target)
        if sha256(target)!=info['artefacto_sha256']:raise ValueError('Falló la verificación de la copia.')
        models[task]={'archivo':version+'/'+target.name,'sha256':info['artefacto_sha256'],
            'nombre':info['modelo'],'algoritmo':info['algoritmo'],'parametros':info['parametros']}
    dev=df.loc[manifest['particion']['desarrollo']]
    options={'categories':sorted(dev.Category.unique().tolist()),
        'content_ratings':sorted(dev['Content Rating'].unique().tolist()),'types':['Free','Paid'],
        'price_max':float(dev.Price.max())}
    config={'schema_version':1,'perfil':'2026_usd_6_entradas','features':FEATURES,
        'protocolo_sha256':digest,'versiones':manifest['versiones'],'modelos':models,
        'opciones':options,'metricas_finales':{t:final['tareas'][t]['candidato'] for t in ['regresion','clasificacion']},
        'activado_utc':datetime.now(timezone.utc).isoformat()}
    # Respaldar SQLite con su API antes de que la app cree la nueva tabla.
    db=root/'app_predict.db';backup=None
    if db.is_file():
        folder=root/'backups';folder.mkdir(exist_ok=True)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        backup=folder/f'app_predict_antes_fase4_{stamp}.db'
        with closing(sqlite3.connect(db)) as source, closing(sqlite3.connect(backup)) as target:
            with target:
                source.backup(target)
    current=modern/'activo.json';before=current.read_bytes() if current.exists() else None
    guardar(current,config)
    try:
        cargar(root)
    except Exception:
        if before is not None:current.write_bytes(before)
        else:current.unlink()
        raise
    if originals!={name:sha256(base/name) for name in originals}:
        raise AssertionError('Cambió un modelo original.')
    return config,backup


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=ROOT/'docs'/'protocolo_final_2026.json')
    args=parser.parse_args()
    try:
        info,backup=activar(args.selection,args.prepared,args.protocol)
        print('Perfil 2026 activado: '+info['modelos']['regresion']['nombre']+' + '+info['modelos']['clasificacion']['nombre'])
        print('Candidatos congelados; sin entrenamiento o nueva evaluación. Modelos originales conservados.')
        if backup:print(f'Respaldo de base de datos: {backup}')
    except (ValueError,OSError,KeyError,ImportError) as exc:
        parser.exit(1,f'ERROR: {exc}\n')


if __name__=='__main__':main()
