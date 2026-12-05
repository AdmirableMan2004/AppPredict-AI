"""Evaluacion final interna 2026 de candidatos congelados; no selecciona ni reajusta."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import platform
import traceback

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             log_loss, mean_absolute_error, mean_squared_error, r2_score)
from threadpoolctl import threadpool_limits

import entrenar_2026 as runner
import entrenar_v3 as motor
from preparar_2026 import FEATURES_2026, CAT_2026, NUM_2026, sha256

ROOT = Path(__file__).resolve().parent
TASKS = ['regresion', 'clasificacion']
LABELS = ['Baja', 'Media', 'Alta']
REGLAS = {
    'rating': 'Recortar predicciones a [1,5], conservando tambien las originales.',
    'metricas_regresion': ['MAE', 'RMSE', 'R2'],
    'metricas_clasificacion': ['Accuracy', 'F1_Weighted', 'F1_Macro', 'LogLoss', 'Brier_multiclase'],
    'referencias_regresion': ['mean', 'median'],
    'referencia_clasificacion': 'prior',
    'probabilidades': 'Sin calibrar; no representan probabilidad de exito comercial.',
    'permutacion': {'repeticiones': 5, 'semilla': 42, 'jobs': 1, 'uso': 'Solo descriptivo; sin seleccion posterior.'},
    'uso_holdout': 'Una evaluacion interna del protocolo congelado; sin ajustes posteriores con esta reserva.',
}


def leer_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def huella(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def construir_protocolo(selection):
    """Construccion previa a la evaluacion; se entrega un JSON ya congelado, sin CLI generadora."""
    selection = Path(selection)
    manifest, scores = leer_json(selection / 'ejecucion.json'), leer_json(selection / 'metricas_seleccion.json')
    return {'protocolo': 'evaluacion_final_interna_2026_v1',
            'evaluador_sha256': sha256(Path(__file__)),
            'ejecucion_sha256': sha256(selection / 'ejecucion.json'),
            'metricas_seleccion_sha256': sha256(selection / 'metricas_seleccion.json'),
            'datos_preparados_sha256': manifest['datos_preparados_sha256'],
            'preparacion_json_sha256': manifest['preparacion_json_sha256'],
            'particion_sha256': huella(manifest['particion']),
            'apps_desarrollo': len(manifest['particion']['desarrollo']),
            'apps_reservadas': len(manifest['particion']['holdout_reservado']),
            'perfil': manifest['perfil'], 'features': manifest['features'],
            'versiones': manifest['versiones'], 'codigo_sha256': manifest['codigo_sha256'],
            'candidatos': scores['tareas'], 'reglas': REGLAS}


def versiones_actuales(expected):
    result = {'python': platform.python_version(), 'sklearn': sklearn.__version__,
              'pandas': pd.__version__, 'numpy': np.__version__, 'joblib': joblib.__version__}
    for name in ['catboost', 'xgboost']:
        if name in expected:
            result[name] = importlib.import_module(name).__version__
    return result


def validar(selection, prepared, protocol):
    """Verifica procedencia antes de deserializar. No calcula predicciones ni metricas."""
    selection, prepared = Path(selection), Path(prepared)
    frozen = leer_json(protocol)
    if frozen.get('reglas') != REGLAS or frozen.get('protocolo') != 'evaluacion_final_interna_2026_v1':
        raise ValueError('El protocolo no coincide con las reglas de evaluacion implementadas.')
    for name, key in [('ejecucion.json', 'ejecucion_sha256'),
                      ('metricas_seleccion.json', 'metricas_seleccion_sha256')]:
        if sha256(selection / name) != frozen[key]:
            raise ValueError(f'{name} no corresponde al protocolo congelado.')
    m, s = leer_json(selection / 'ejecucion.json'), leer_json(selection / 'metricas_seleccion.json')
    if (m.get('estado') != 'seleccionado_sin_evaluar_holdout' or m.get('modo') != 'seleccion'
            or s.get('modo') != 'seleccion' or s.get('evaluacion_holdout') != 'pendiente'
            or s.get('folds_seleccion') != 5 or set(s.get('tareas', {})) != set(TASKS)):
        raise ValueError('Se requiere la seleccion completa de cinco folds y ambas tareas, sin evaluar holdout.')
    if (m.get('perfil') != '2026_usd_6_entradas' or s.get('perfil') != m['perfil']
            or m.get('features') != FEATURES_2026 or m.get('categoricas') != CAT_2026
            or m.get('numericas') != NUM_2026 or m.get('semilla') != 42):
        raise ValueError('Perfil, entradas o semilla incoherentes.')
    if construir_protocolo(selection) != frozen:
        raise ValueError('El contenido no coincide con el protocolo congelado.')
    # Comprobar bytes de datos antes de abrirlos y antes de cargar objetos joblib.
    for name, key in [('apps_preparadas.csv', 'datos_preparados_sha256'),
                      ('preparacion.json', 'preparacion_json_sha256')]:
        if sha256(prepared / name) != m[key]:
            raise ValueError(f'{name}: SHA256 distinto al utilizado para entrenar.')
    for name, digest in m['codigo_sha256'].items():
        if name not in ['entrenar_2026.py', 'entrenar_v3.py', 'modelos_boosting.py']:
            raise ValueError('Archivo de codigo inesperado en el manifiesto.')
        if sha256(ROOT / name) != digest:
            raise ValueError(f'{name}: el codigo difiere del entrenamiento.')
    actual = versiones_actuales(m['versiones'])
    for name, expected in m['versiones'].items():
        value = actual.get(name)
        equal = (value is not None and value.split('.')[:2] == expected.split('.')[:2]) if name == 'python' else value == expected
        if not equal:
            raise ValueError(f'Version incompatible de {name}: entrenamiento={expected}, actual={value}. No se cargaron modelos.')
    for task, result in s['tareas'].items():
        filename = result['artefacto']
        if filename != Path(filename).name or '/' in filename or '\\' in filename:
            raise ValueError('Nombre de artefacto invalido.')
        if sha256(selection / filename) != result['artefacto_sha256']:
            raise ValueError(f'{task}: el artefacto fue modificado.')
        if result['criterio_seleccion'] != ('MAE_CV' if task == 'regresion' else 'F1_Macro_CV'):
            raise ValueError('Criterio de seleccion inesperado.')
    df, prep, _ = runner.cargar_preparacion(prepared)
    if prep['fuentes_sha256'] != m['fuentes_sha256']:
        raise ValueError('Fuentes diferentes a las del entrenamiento.')
    dev, test = runner.reservar_particion(df)
    if m['particion'] != {'desarrollo': dev, 'holdout_reservado': test}:
        raise ValueError('La particion no coincide con la seleccion.')
    for task in TASKS:
        if len(runner.datos_tarea(df, dev, task)[1]) != s['tareas'][task]['filas_desarrollo']:
            raise ValueError('Filas de desarrollo incoherentes.')
    return df, m, s, frozen, actual


def cargar_modelos(selection, scores):
    models = {}
    for task in TASKS:
        info = scores['tareas'][task]
        estimator = joblib.load(Path(selection) / info['artefacto'])
        if list(estimator.feature_names_in_) != FEATURES_2026:
            raise ValueError(f'{task}: entradas del pipeline distintas a las declaradas.')
        if motor.parametros_elegidos(estimator) != {k: info[k] for k in ['algoritmo', 'parametros']}:
            raise ValueError(f'{task}: modelo o parametros distintos a los declarados.')
        if task == 'clasificacion' and set(estimator.classes_) != set(LABELS):
            raise ValueError('El clasificador debe contener Baja, Media y Alta.')
        models[task] = estimator
    return models


def probabilidades_ordenadas(estimator, X):
    classes = list(estimator.classes_)
    proba = np.asarray(estimator.predict_proba(X), dtype=float)[:, [classes.index(c) for c in LABELS]]
    if (proba.shape != (len(X), 3) or not np.isfinite(proba).all()
            or (proba < 0).any() or (proba > 1).any()
            or not np.allclose(proba.sum(axis=1), 1, atol=1e-6)):
        raise ValueError('Probabilidades invalidas.')
    return proba


def metricas_regresion(y, pred):
    pred = np.clip(np.asarray(pred, dtype=float), 1, 5)
    if not np.isfinite(pred).all():
        raise ValueError('Predicciones no finitas.')
    return {'MAE': float(mean_absolute_error(y, pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y, pred))), 'R2': float(r2_score(y, pred))}


def metricas_clasificacion(y, pred, proba):
    # log_loss usa orden alfabetico interno; alinear explicitamente sus columnas.
    alphabetic = sorted(LABELS)
    ordered = proba[:, [LABELS.index(c) for c in alphabetic]]
    onehot = (np.asarray(y)[:, None] == np.array(LABELS)[None, :]).astype(float)
    return {'Accuracy': float(accuracy_score(y, pred)),
            'F1_Weighted': float(motor.f1_weighted_multiclase(y, pred)),
            'F1_Macro': float(motor.f1_macro_multiclase(y, pred)),
            'LogLoss': float(log_loss(y, ordered, labels=alphabetic)),
            'Brier_multiclase': float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))}


def evaluar_tarea(task, df, dev, test, estimator, out):
    Xd, yd = runner.datos_tarea(df, dev, task)
    Xt, yt = runner.datos_tarea(df, test, task)
    if len(yt) < 2 or (task == 'clasificacion' and set(yt) != set(LABELS)):
        raise ValueError('La reserva no permite calcular todas las metricas previstas.')
    pred = estimator.predict(Xt)  # El pipeline seleccionado nunca se vuelve a ajustar.
    result = {'apps_evaluadas': len(yt), 'referencias': {}}
    if task == 'regresion':
        if not np.isfinite(pred).all():
            raise ValueError('Predicciones de rating no finitas.')
        clipped = np.clip(pred, 1, 5)
        result['candidato'] = metricas_regresion(yt, clipped)
        rows = pd.DataFrame({'App_ID': Xt.index, 'real': yt.to_numpy(),
                             'predicha_original': pred, 'predicha': clipped,
                             'error_absoluto': np.abs(yt.to_numpy() - clipped)})
        for strategy in REGLAS['referencias_regresion']:
            baseline = DummyRegressor(strategy=strategy).fit(np.zeros((len(yd), 1)), yd)
            bp = baseline.predict(np.zeros((len(yt), 1)))
            result['referencias'][strategy] = metricas_regresion(yt, bp)
            result['referencias'][strategy]['constante_desarrollo'] = float(baseline.constant_.ravel()[0])
            rows['referencia_' + strategy] = bp
        rows.to_csv(out / 'predicciones_regresion.csv', index=False)
        groups = pd.cut(rows.real, [0.999, 3, 4, 5], labels=['1 a 3', 'mayor de 3 hasta 4', 'mayor de 4 hasta 5'])
        grouped = rows.assign(tramo=groups).groupby('tramo', observed=False).agg(
            apps=('real', 'size'), rating_real_medio=('real', 'mean'),
            rating_predicho_medio=('predicha', 'mean'), MAE=('error_absoluto', 'mean'))
        grouped.to_csv(out / 'rating_por_tramos.csv')
    else:
        proba = probabilidades_ordenadas(estimator, Xt)
        result['candidato'] = metricas_clasificacion(yt, pred, proba)
        baseline = DummyClassifier(strategy='prior').fit(np.zeros((len(yd), 1)), yd)
        bp = baseline.predict(np.zeros((len(yt), 1)))
        bproba = probabilidades_ordenadas(baseline, np.zeros((len(yt), 1)))
        result['referencias']['prior'] = metricas_clasificacion(yt, bp, bproba)
        result['referencias']['prior']['frecuencias_desarrollo'] = dict(zip(LABELS, bproba[0].tolist()))
        rows = pd.DataFrame({'App_ID': Xt.index, 'real': yt.to_numpy(), 'predicha': pred,
                             'referencia_prior': bp, **{f'prob_{c}': proba[:, i] for i, c in enumerate(LABELS)},
                             'prob_max': proba.max(axis=1)})
        rows.to_csv(out / 'predicciones_clasificacion.csv', index=False)
        matrix = pd.DataFrame(confusion_matrix(yt, pred, labels=LABELS), index=LABELS, columns=LABELS)
        matrix.to_csv(out / 'matriz_confusion.csv', index_label='Real / Predicha')
        matrix.div(matrix.sum(axis=1), axis=0).to_csv(out / 'matriz_confusion_normalizada.csv', index_label='Real / Predicha')
        pd.DataFrame(classification_report(yt, pred, labels=LABELS, target_names=LABELS,
            output_dict=True, zero_division=0)).T.to_csv(out / 'reporte_clasificacion.csv')
        bins = pd.cut(rows.prob_max, np.linspace(0, 1, 11), include_lowest=True)
        rows.assign(intervalo=bins, acierto=rows.real.eq(rows.predicha)).groupby('intervalo', observed=False).agg(
            apps=('real', 'size'), probabilidad_media=('prob_max', 'mean'),
            frecuencia_acierto=('acierto', 'mean')).to_csv(out / 'probabilidades_por_intervalos.csv')
    importance = permutation_importance(estimator, Xt, yt, n_repeats=5, random_state=42,
        n_jobs=1, scoring=motor.scoring_for(task)['MAE' if task == 'regresion' else 'F1_Macro'])
    pd.DataFrame({'variable': FEATURES_2026, 'disminucion_score_media': importance.importances_mean,
                  'desviacion': importance.importances_std,
                  **{f'repeticion_{i+1}': importance.importances[:, i] for i in range(5)}}).to_csv(
                      out / f'importancia_permutacion_{task}.csv', index=False)
    return result


def graficos(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matrix = pd.read_csv(out / 'matriz_confusion.csv', index_col=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap='Blues')
    ax.set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS,
           xlabel='Predicha', ylabel='Real', title='Holdout interno 2026: popularidad')
    for i in range(3):
        for j in range(3):
            value = int(matrix.iloc[i, j])
            ax.text(j, i, str(value), ha='center', va='center',
                    color='white' if value > matrix.to_numpy().max() / 2 else 'black')
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(out / 'matriz_confusion.png', dpi=160); plt.close(fig)
    rows = pd.read_csv(out / 'predicciones_regresion.csv')
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(rows.real, rows.predicha, s=10, alpha=.25, color='#2879b9')
    ax.plot([1, 5], [1, 5], '--', color='gray')
    ax.set(xlabel='Rating observado', ylabel='Rating estimado', xlim=(1, 5), ylim=(1, 5),
           title='Holdout interno 2026: calificacion')
    fig.tight_layout(); fig.savefig(out / 'rating_real_predicho.png', dpi=160); plt.close(fig)


def informe(metrics, out):
    lines = ['# Evaluacion final interna 2026', '',
             'Candidatos fijados antes de abrir la reserva. Sin nuevo entrenamiento ni ajuste con holdout.', '',
             '| Tarea | Modelo | MAE | RMSE | R2 | Accuracy | F1 Macro | F1 Weighted | LogLoss |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for task, data in metrics['tareas'].items():
        for name, values in [(data['modelo'], data['candidato']), *data['referencias'].items()]:
            cells = [task, name] + [f'{values[k]:.6f}' if k in values else '' for k in
                                      ['MAE', 'RMSE', 'R2', 'Accuracy', 'F1_Macro', 'F1_Weighted', 'LogLoss']]
            lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', 'Accuracy y F1 estan en escala 0 a 1; MAE/RMSE en estrellas.',
        'Brier multiclase: media de la suma de errores cuadrados de las tres probabilidades (rango 0 a 2).',
        'La referencia prior predice la clase mayoritaria; sus probabilidades son las frecuencias de desarrollo.',
        'Las importancias por permutacion son descriptivas; una disminucion positiva indica aporte al score.',
        'En regresion se usa -MAE: la disminucion se interpreta como aumento de MAE en estrellas.',
        'No se emplean estas importancias para reajustar usando esta misma reserva.', '',
        '## Limites de la evidencia', '',
        'Una sola reserva interna de aplicaciones capturadas en 2026, cohorte USD; no validacion externa, temporal o especifica de Peru.',
        'Las aplicaciones ya estaban publicadas: no prueba que se prediga el resultado futuro de nuevos lanzamientos.',
        'Los resultados de seleccion CV pueden ser optimistas y se mantienen separados de este informe.',
        'Las metricas de 2018 y 2026 corresponden a poblaciones y entradas diferentes; no son una comparacion controlada.',
        'Las probabilidades no estan calibradas y no son un porcentaje de exito comercial ni un intervalo de confianza.',
        'No se activa automaticamente ningun modelo en la aplicacion web.', '']
    (out / 'INFORME_FINAL_2026.md').write_text('\n'.join(lines), encoding='utf-8')


def ejecutar(selection, prepared, protocol, check_only=False, registry_root=None):
    selection, prepared, protocol = Path(selection).resolve(), Path(prepared).resolve(), Path(protocol).resolve()
    df, manifest, scores, frozen, versions = validar(selection, prepared, protocol)
    if check_only:
        cargar_modelos(selection, scores)  # Inspeccion de esquema; sin fit/predict.
        print('Verificacion correcta: protocolo, datos, particion, versiones y candidatos coinciden. Holdout sin evaluar.')
        return None
    dev, test = manifest['particion']['desarrollo'], manifest['particion']['holdout_reservado']
    key = huella({'datos': manifest['datos_preparados_sha256'], 'reserva': sorted(test)})
    registry_root = Path(registry_root) if registry_root is not None else ROOT / 'experiments' / 'v3_2026' / 'evaluaciones'
    registry_root.mkdir(parents=True, exist_ok=True)
    registry = registry_root / f'holdout_{key}.json'
    digest = huella(frozen)
    out = selection / 'evaluacion_final_2026'
    state = {'estado': 'en_proceso', 'protocolo_sha256': digest, 'salida': str(out),
             'inicio_utc': datetime.now(timezone.utc).isoformat()}
    if registry.exists():
        old = leer_json(registry)
        if old.get('protocolo_sha256') != digest:
            raise ValueError('Esta reserva ya fue abierta con otro protocolo. No reutilizarla para elegir nuevos candidatos.')
        if old['estado'] == 'completado':
            saved = Path(old['salida']) / 'metricas_finales.json'
            for name, expected in old['archivos_sha256'].items():
                if sha256(Path(old['salida']) / name) != expected:
                    raise ValueError('Un resultado guardado fue modificado; revisar el registro de evaluacion.')
            print(f'Evaluacion ya completada. Se reutilizan resultados: {saved}')
            return leer_json(saved)
        if old['estado'] != 'fallido':
            raise ValueError('Existe una evaluacion en proceso. Revisar su estado antes de continuar.')
        # Solo se puede reintentar el mismo protocolo si la ejecucion fallo.
        motor.guardar_json(registry, state)
    else:
        with registry.open('x', encoding='utf-8') as handle:
            json.dump(state, handle, ensure_ascii=False, indent=2)
    try:
        out.mkdir(exist_ok=True)
        motor.guardar_json(out / 'protocolo_aplicado.json', frozen)
        models = cargar_modelos(selection, scores)
        result = {'evaluacion': 'holdout_interno_final', 'perfil': manifest['perfil'],
                  'apps_reservadas': len(test), 'protocolo_sha256': digest, 'tareas': {}}
        with threadpool_limits(limits=1):
            for task in TASKS:
                print(f'Evaluacion final [{task}]: candidato congelado y referencias.', flush=True)
                result['tareas'][task] = {'modelo': scores['tareas'][task]['modelo'],
                    **evaluar_tarea(task, df, dev, test, models[task], out)}
        graficos(out)
        motor.guardar_json(out / 'metricas_finales.json', result)
        informe(result, out)
        motor.guardar_json(out / 'evaluacion.json', {'estado': 'completado', 'versiones': versions,
            'codigo_evaluador_sha256': sha256(Path(__file__)), 'seleccion': str(selection),
            'preparacion': str(prepared), 'protocolo_sha256': digest, 'particion': manifest['particion'],
            'candidatos_sha256': {t: scores['tareas'][t]['artefacto_sha256'] for t in TASKS},
            'reglas': REGLAS, 'fin_utc': datetime.now(timezone.utc).isoformat()})
        state.update(estado='completado', archivos_sha256={p.name: sha256(p) for p in out.iterdir() if p.is_file()})
        motor.guardar_json(registry, state)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(f'Resultados finales: {out}')
        return result
    except Exception:
        state.update(estado='fallido', error=traceback.format_exc())
        motor.guardar_json(registry, state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'docs' / 'protocolo_final_2026.json')
    parser.add_argument('--check-only', action='store_true', help='Verificar sin predecir ni medir holdout.')
    args = parser.parse_args()
    try:
        ejecutar(args.selection, args.prepared, args.protocol, args.check_only)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        parser.exit(1, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
