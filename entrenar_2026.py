"""Seleccion de modelos 2026 con seis entradas y holdout interno reservado."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from time import perf_counter
import traceback
import warnings
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

import entrenar_v3 as motor
from preparar_2026 import CAT_2026, NUM_2026, FEATURES_2026, sha256

ROOT = Path(__file__).resolve().parent


def cargar_preparacion(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'preparacion.json').read_text(encoding='utf-8'))
    if manifest.get('estado') != 'preparado_sin_entrenar' or manifest.get('perfil') != '2026_usd_6_entradas':
        raise ValueError('Se requiere una preparacion del perfil 2026_usd_6_entradas.')
    if manifest.get('features') != FEATURES_2026:
        raise ValueError('Las seis entradas no coinciden con el perfil de entrenamiento.')
    path = folder / 'apps_preparadas.csv'
    df = pd.read_csv(path, low_memory=False)
    required = {'App_ID', 'App', 'Rating', 'Installs', 'Popularity_Class', *FEATURES_2026}
    if missing := required.difference(df.columns):
        raise ValueError(f'Columnas ausentes: {sorted(missing)}')
    ids = df.App_ID.astype('string').str.strip()
    if ids.isna().any() or ids.eq('').any() or ids.duplicated().any():
        raise ValueError('App_ID ausente o duplicado: no se puede separar por aplicacion.')
    df['App_ID'] = ids
    for col in NUM_2026 + ['Rating', 'Installs']:
        values = pd.to_numeric(df[col], errors='coerce')
        if (df[col].notna() & values.isna()).any() or np.isinf(values.dropna()).any():
            raise ValueError(f'{col}: numeros invalidos.')
        df[col] = values
    if df[FEATURES_2026].isna().any().any():
        raise ValueError('La preparacion 2026 esperaba seis entradas completas.')
    if (df.Rating.notna() & ~df.Rating.between(1, 5)).any():
        raise ValueError('Rating invalido: los objetivos ausentes deben estar vacios, no ser cero.')
    if (df.Installs.isna().any() or (df.Installs < 0).any() or df.Installs.mod(1).ne(0).any()):
        raise ValueError('Installs no valido.')
    expected = np.select([df.Installs < 10000, df.Installs <= 100000], ['Baja', 'Media'], default='Alta')
    if not np.array_equal(expected, df.Popularity_Class.to_numpy()):
        raise ValueError('Las clases de popularidad no coinciden con los umbrales declarados.')
    for col in ['Ad_Supported', 'In_App_Purchases']:
        if not df[col].isin([0, 1]).all():
            raise ValueError(f'{col} solo admite 0 o 1.')
    if (not df.Type.isin(['Free', 'Paid']).all() or (df.Price < 0).any()
            or (df.Type.eq('Free') & df.Price.ne(0)).any()
            or (df.Type.eq('Paid') & df.Price.le(0)).any()):
        raise ValueError('Tipo y precio incoherentes.')
    for col in CAT_2026:
        if df[col].astype('string').str.strip().eq('').any():
            raise ValueError(f'{col}: categoria vacia.')
        df[col] = df[col].astype(object)
    audit = manifest.get('auditoria', {})
    if audit.get('apps_usd') != len(df) or audit.get('rating_valido_usd') != int(df.Rating.notna().sum()):
        raise ValueError('Los conteos no coinciden con preparacion.json.')
    indexed = df.set_index('App_ID')
    if not indexed.index.is_unique:
        raise ValueError('App_ID debe formar un indice unico.')
    return indexed.sort_index(), manifest, sha256(path)


def reservar_particion(df):
    # Una sola reserva por app para AMBAS tareas. El orden estable evita depender
    # de como se haya ordenado el CSV. Estratificacion solo para formar el split.
    df = df.sort_index()
    dev_ids, test_ids = train_test_split(df.index.to_numpy(), test_size=.20,
                                        random_state=motor.SEED, stratify=df.Popularity_Class)
    if set(dev_ids) & set(test_ids):
        raise AssertionError('Aplicaciones compartidas entre desarrollo y holdout.')
    return dev_ids.tolist(), test_ids.tolist()


def datos_tarea(df, ids, task):
    subset = df.loc[ids]
    target = 'Rating' if task == 'regresion' else 'Popularity_Class'
    subset = subset.dropna(subset=[target])
    return subset[FEATURES_2026], subset[target]


def seleccionar_tarea(df, dev_ids, task, modelos, folds, iterations, jobs, out, nested=False,
                      extra_spaces=None):
    # Esta funcion recibe solo IDs de desarrollo. No recibe el holdout.
    X, y = datos_tarea(df, dev_ids, task)
    if len(y) < folds * 2 or (task == 'clasificacion' and y.value_counts().min() < folds):
        raise ValueError('Datos insuficientes para el numero de folds solicitado.')
    if nested:
        summary = motor.evaluacion_anidada(modelos, X, y, task, folds, iterations,
                                          jobs, out, CAT_2026, NUM_2026, extra_spaces)
        if task == 'clasificacion':
            preds = pd.read_csv(out / 'anidada_clasificacion_predicciones.csv')
            matrix = pd.DataFrame(confusion_matrix(preds.real, preds.predicha, labels=motor.LABELS),
                                  index=motor.LABELS, columns=motor.LABELS)
            matrix.to_csv(out / 'desarrollo_anidado_matriz_confusion.csv', index_label='Real / Predicha')
            pd.DataFrame(classification_report(preds.real, preds.predicha, labels=motor.LABELS,
                output_dict=True, zero_division=0)).T.to_csv(out / 'desarrollo_anidado_reporte_clasificacion.csv')
    else:
        summary = None
    best, name, table = motor.buscar(modelos, X, y, task, folds, iterations, jobs, out,
                                    CAT_2026, NUM_2026, extra_spaces)
    filename = 'candidato_rating_2026.joblib' if task == 'regresion' else 'candidato_popularidad_2026.joblib'
    joblib.dump(best, out / filename, compress=3)
    loaded = joblib.load(out / filename)
    np.testing.assert_array_equal(best.predict(X.iloc[:5]), loaded.predict(X.iloc[:5]))
    primary = 'MAE_CV' if task == 'regresion' else 'F1_Macro_CV'
    result = {'modelo': name, **motor.parametros_elegidos(best),
              'filas_desarrollo': len(X), 'criterio_seleccion': primary,
              'valor_CV_seleccion': float(table.iloc[0][primary]),
              'anidada_desarrollo': summary,
              'artefacto': filename, 'artefacto_sha256': sha256(out / filename)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True, help='Carpeta de preparacion 2026.')
    parser.add_argument('--quick', action='store_true', help='Prueba tecnica de dos folds y candidatos reducidos.')
    parser.add_argument('--check-only', action='store_true', help='Valida datos y guarda la particion sin entrenar.')
    parser.add_argument('--nested', action='store_true', help='CV anidada opcional de cinco por cinco en desarrollo.')
    parser.add_argument('--task', choices=['ambas', 'regresion', 'clasificacion'], default='ambas')
    parser.add_argument('--jobs', type=int, choices=[1, 2], default=2)
    parser.add_argument('--search-iterations', type=int, default=3)
    parser.add_argument('--boosting-extra', action='store_true', help='Incluye CatBoost y XGBoost; requiere sus dependencias.')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'experiments' / 'v3_2026')
    args = parser.parse_args()
    if not 1 <= args.search_iterations <= 20:
        parser.error('--search-iterations debe estar entre 1 y 20')
    if (args.quick and args.nested) or (args.check_only and (args.quick or args.nested)):
        parser.error('Los modos check-only, quick y nested son excluyentes.')
    for protected in [ROOT / 'models', ROOT / 'app', ROOT / 'dataset', args.prepared]:
        if args.output_root.resolve().is_relative_to(protected.resolve()):
            parser.error('El destino no puede estar dentro de modelos, app, datos o la preparacion de entrada.')
    df, prep_manifest, data_sha = cargar_preparacion(args.prepared)
    extra_versions = {}
    if args.boosting_extra:
        from modelos_boosting import verificar_dependencias
        extra_versions = verificar_dependencias()
    dev_ids, test_ids = reservar_particion(df)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    mode = 'check' if args.check_only else ('quick' if args.quick else 'seleccion')
    out = args.output_root / f'{mode}_{stamp}_{uuid4().hex[:8]}'
    out.mkdir(parents=True, exist_ok=False)
    versions = {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                'pandas': pd.__version__, 'numpy': np.__version__, 'joblib': joblib.__version__, **extra_versions}
    manifest = {'estado': 'en_proceso', 'perfil': '2026_usd_6_entradas', 'modo': mode,
                'versiones': versions, 'argumentos': vars(args), 'semilla': motor.SEED,
                'preparacion': str(args.prepared.resolve()), 'datos_preparados_sha256': data_sha,
                'preparacion_json_sha256': sha256(args.prepared / 'preparacion.json'),
                'fuentes_sha256': prep_manifest['fuentes_sha256'],
                'codigo_sha256': {'entrenar_2026.py': sha256(Path(__file__)),
                                  'entrenar_v3.py': sha256(Path(motor.__file__))},
                'features': FEATURES_2026, 'categoricas': CAT_2026, 'numericas': NUM_2026,
                'particion': {'desarrollo': dev_ids, 'holdout_reservado': test_ids},
                'evaluacion_holdout': 'PENDIENTE. No se predice ni se mide durante la seleccion.',
                'alcance': 'Validacion interna de la cohorte USD 2026; no prueba externa o temporal.'}
    if args.boosting_extra:
        manifest['codigo_sha256']['modelos_boosting.py'] = sha256(ROOT / 'modelos_boosting.py')
        manifest['boosting_extra'] = {'representacion': 'Mismo OneHot y escalado ajustados dentro de cada fold',
                                     'pesos_clasificacion': 'Calculados unicamente con y del entrenamiento de cada fold',
                                     'categorias_nativas_catboost': False}
    motor.guardar_json(out / 'ejecucion.json', manifest)
    original_files = [p for p in (ROOT / 'models').glob('*') if p.is_file()]
    original_hashes = {str(p): sha256(p) for p in original_files}
    started = perf_counter()
    try:
        print(f'Perfil 2026: {len(df)} apps | desarrollo: {len(dev_ids)} | holdout reservado: {len(test_ids)}', flush=True)
        print('Seis entradas: ' + ', '.join(FEATURES_2026), flush=True)
        for task in ['regresion', 'clasificacion']:
            if args.task in ['ambas', task]:
                X, _ = datos_tarea(df, dev_ids, task)
                print(f'[{task}] filas de desarrollo con objetivo valido: {len(X)}', flush=True)
        print('El conjunto reservado no se evalua en esta ejecucion.', flush=True)
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter('always')
            if not args.check_only:
                folds = 2 if args.quick else 5
                iterations = 1 if args.quick else args.search_iterations
                modelos = motor.candidatos(args.quick)
                extra_spaces = None
                if args.boosting_extra:
                    from modelos_boosting import ampliar_candidatos
                    modelos, extra_spaces = ampliar_candidatos(modelos, args.quick)
                metrics = {'modo': mode, 'perfil': '2026_usd_6_entradas',
                           'folds_seleccion': folds,
                           'aviso_CV': 'Las puntuaciones utilizadas para elegir pueden ser optimistas.',
                           'evaluacion_holdout': 'pendiente', 'tareas': {}}
                # Reusar exactamente el motor y presupuesto del experimento anterior.
                for task, candidates in zip(['regresion', 'clasificacion'], modelos):
                    if args.task in ['ambas', task]:
                        metrics['tareas'][task] = seleccionar_tarea(
                            df, dev_ids, task, candidates, folds, iterations, args.jobs, out, args.nested,
                            extra_spaces)
                        motor.guardar_json(out / 'metricas_seleccion.json', metrics)
                print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
            (out / 'advertencias.txt').write_text('\n'.join(str(w.message) for w in caught), encoding='utf-8')
        if original_hashes != {str(p): sha256(p) for p in original_files}:
            raise AssertionError('Cambio inesperado en los modelos originales.')
        manifest['modelos_originales_sha256'] = original_hashes
        manifest['estado'] = 'verificado_sin_entrenar' if args.check_only else 'seleccionado_sin_evaluar_holdout'
    except Exception:
        manifest['estado'] = 'fallido'
        (out / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    finally:
        manifest['duracion_segundos'] = perf_counter() - started
        motor.guardar_json(out / 'ejecucion.json', manifest)
        print(f'Archivos de esta ejecucion: {out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
