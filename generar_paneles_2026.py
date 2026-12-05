"""Preparar estadísticas agregadas para los paneles, sin entrenar ni predecir."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

import entrenar_2026 as entrenamiento
from evaluar_2026 import metricas_regresion, metricas_clasificacion
from preparar_2026 import FEATURES_2026, sha256

ROOT = Path(__file__).resolve().parent
LABELS = ['Baja', 'Media', 'Alta']


def leer(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def huella(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def registros(path, index_name=None):
    frame = pd.read_csv(path)
    if index_name:
        frame = frame.rename(columns={frame.columns[0]: index_name})
    return json.loads(frame.to_json(orient='records', force_ascii=False, double_precision=15))


def resumen(df, categoria=None):
    rating = df.Rating.dropna()
    paid = df.loc[df.Type.eq('Paid'), 'Price']
    counts, _ = np.histogram(rating, bins=[1, 2, 3, 4, 5])
    return {'categoria': categoria, 'apps': len(df), 'ratings': len(rating),
        'sin_rating': int(df.Rating.isna().sum()),
        'rating_medio': float(rating.mean()) if len(rating) else None,
        'rating_mediano': float(rating.median()) if len(rating) else None,
        'gratuitas': int(df.Type.eq('Free').sum()), 'pago': len(paid),
        'precio_mediano_pago': float(paid.median()) if len(paid) else None,
        'publicidad': int(df.Ad_Supported.sum()), 'compras': int(df.In_App_Purchases.sum()),
        'popularidad': [int(df.Popularity_Class.eq(c).sum()) for c in LABELS],
        'rating_histograma': counts.tolist()}


def comprobar_fuentes(prepared, selection):
    df, prep, data_sha = entrenamiento.cargar_preparacion(prepared)
    manifest = leer(selection / 'ejecucion.json')
    cv = leer(selection / 'metricas_seleccion.json')
    final_dir = selection / 'evaluacion_final_2026'
    final_manifest = leer(final_dir / 'evaluacion.json')
    final = leer(final_dir / 'metricas_finales.json')
    protocol = leer(final_dir / 'protocolo_aplicado.json')
    if (manifest.get('estado') != 'seleccionado_sin_evaluar_holdout'
            or manifest.get('perfil') != '2026_usd_6_entradas'
            or manifest.get('features') != FEATURES_2026 or cv.get('modo') != 'seleccion'
            or cv.get('folds_seleccion') != 5 or final_manifest.get('estado') != 'completado'
            or final.get('evaluacion') != 'holdout_interno_final'):
        raise ValueError('Se requieren selección completa y evaluación final del perfil 2026.')
    if data_sha != manifest['datos_preparados_sha256'] or prep['fuentes_sha256'] != manifest['fuentes_sha256']:
        raise ValueError('Los datos preparados no corresponden a la selección.')
    if (sha256(selection/'ejecucion.json') != protocol['ejecucion_sha256']
            or sha256(selection/'metricas_seleccion.json') != protocol['metricas_seleccion_sha256']
            or huella(protocol) != final['protocolo_sha256']
            or huella(protocol) != final_manifest['protocolo_sha256']
            or protocol['datos_preparados_sha256'] != data_sha):
        raise ValueError('El protocolo o los resultados no corresponden a esta selección.')
    dev, holdout = entrenamiento.reservar_particion(df)
    partition = {'desarrollo': dev, 'holdout_reservado': holdout}
    if manifest['particion'] != partition or final_manifest['particion'] != partition:
        raise ValueError('Partición final incoherente.')
    if final['apps_reservadas'] != len(holdout):
        raise ValueError('Conteo de reserva incoherente.')
    matrix = None
    for task in ['regresion', 'clasificacion']:
        info = cv['tareas'][task]
        if (sha256(selection/info['artefacto']) != info['artefacto_sha256']
                or info != protocol['candidatos'][task]
                or final_manifest['candidatos_sha256'][task] != info['artefacto_sha256']
                or final['tareas'][task]['modelo'] != info['modelo']):
            raise ValueError('Candidato distinto al evaluado.')
        pred = pd.read_csv(final_dir / f'predicciones_{task}.csv')
        _, y = entrenamiento.datos_tarea(df, holdout, task)
        if pred.App_ID.duplicated().any() or set(pred.App_ID) != set(y.index):
            raise ValueError('Predicciones con IDs ausentes, duplicados o ajenos a la reserva.')
        y = y.loc[pred.App_ID]
        if task == 'regresion':
            np.testing.assert_allclose(y, pred.real, rtol=0, atol=1e-12)
            np.testing.assert_allclose(pred.predicha, np.clip(pred.predicha_original, 1, 5), rtol=0, atol=1e-12)
            measured = metricas_regresion(pred.real, pred.predicha)
            _, yd = entrenamiento.datos_tarea(df, dev, task)
            for name, constant in [('mean', float(yd.mean())), ('median', float(yd.median()))]:
                reference = metricas_regresion(y, np.full(len(y), constant))
                for key, value in reference.items():
                    if not np.isclose(value, final['tareas'][task]['referencias'][name][key], rtol=1e-10, atol=1e-12):
                        raise ValueError('Referencia de regresión incoherente.')
            pred['error_absoluto'] = np.abs(pred.real - pred.predicha)
            groups = pd.cut(pred.real, [.999, 3, 4, 5], labels=['1 a 3', 'mayor de 3 hasta 4', 'mayor de 4 hasta 5'])
            summary = pred.assign(tramo=groups).groupby('tramo', observed=False).agg(
                apps=('real','size'), rating_real_medio=('real','mean'),
                rating_predicho_medio=('predicha','mean'), MAE=('error_absoluto','mean'))
            exported = pd.read_csv(final_dir/'rating_por_tramos.csv',index_col=0)
            if exported.index.tolist() != summary.index.tolist():
                raise ValueError('Tramos de rating incoherentes.')
            np.testing.assert_allclose(summary, exported, rtol=1e-10, atol=1e-12, equal_nan=True)
        else:
            if not np.array_equal(y.to_numpy(), pred.real.to_numpy()):
                raise ValueError('Etiquetas reales distintas a la preparación.')
            p = pred[['prob_'+c for c in LABELS]].to_numpy()
            if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                raise ValueError('Probabilidades inválidas.')
            np.testing.assert_allclose(p.sum(axis=1), 1)
            measured = metricas_clasificacion(pred.real, pred.predicha, p)
            _, yd = entrenamiento.datos_tarea(df, dev, task)
            prior = yd.value_counts(normalize=True).reindex(LABELS).to_numpy()
            reference = metricas_clasificacion(y, np.repeat(LABELS[int(prior.argmax())], len(y)), np.tile(prior,(len(y),1)))
            for key, value in reference.items():
                if not np.isclose(value, final['tareas'][task]['referencias']['prior'][key], rtol=1e-10, atol=1e-12):
                    raise ValueError('Referencia de clasificación incoherente.')
            matrix = confusion_matrix(pred.real, pred.predicha, labels=LABELS).tolist()
            np.testing.assert_array_equal(matrix, pd.read_csv(final_dir/'matriz_confusion.csv', index_col=0))
            report = classification_report(pred.real, pred.predicha, labels=LABELS, output_dict=True, zero_division=0)
            exported = pd.read_csv(final_dir/'reporte_clasificacion.csv',index_col=0)
            for label in LABELS:
                for key, value in report[label].items():
                    if not np.isclose(value, exported.loc[label,key], rtol=1e-10, atol=1e-12):
                        raise ValueError('Reporte por clase incoherente.')
            bins = pd.cut(p.max(axis=1), np.linspace(0,1,11), include_lowest=True)
            summary = pred.assign(intervalo=bins,prob_max=p.max(axis=1),acierto=pred.real.eq(pred.predicha)).groupby('intervalo',observed=False).agg(
                apps=('real','size'),probabilidad_media=('prob_max','mean'),frecuencia_acierto=('acierto','mean'))
            np.testing.assert_allclose(summary, pd.read_csv(final_dir/'probabilidades_por_intervalos.csv',index_col=0),rtol=1e-10,atol=1e-12,equal_nan=True)
        if len(pred) != final['tareas'][task]['apps_evaluadas']:
            raise ValueError('Conteo de predicciones incoherente.')
        for key, value in measured.items():
            if not np.isclose(value, final['tareas'][task]['candidato'][key], rtol=1e-10, atol=1e-12):
                raise ValueError(f'Métrica final incoherente: {task}/{key}.')
        importance = pd.read_csv(final_dir/f'importancia_permutacion_{task}.csv')
        if importance.variable.tolist() != FEATURES_2026:
            raise ValueError('Variables de importancia incompatibles.')
        values = importance[[f'repeticion_{i}' for i in range(1,6)]].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError('Importancias no finitas.')
        np.testing.assert_allclose(values.mean(axis=1),importance.disminucion_score_media,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(values.std(axis=1),importance.desviacion,rtol=1e-10,atol=1e-12)
    return df, manifest, cv, final, final_dir, matrix


def construir(prepared, selection):
    df, manifest, cv, final, final_dir, matrix = comprobar_fuentes(Path(prepared), Path(selection))
    profiles = [resumen(df)] + [resumen(group, str(cat)) for cat, group in df.groupby('Category', sort=True)]
    comparisons = {}
    for task in ['regresion', 'clasificacion']:
        table = pd.read_csv(Path(selection)/f'comparacion_{task}.csv')
        columns = ['Modelo'] + [x for x in table.columns if x.endswith('_CV') or x.endswith('_SD')]
        comparisons[task] = json.loads(table[columns].to_json(orient='records', force_ascii=False, double_precision=15))
    return {'schema_version': 1, 'generado_utc': datetime.now(timezone.utc).isoformat(),
        'dataset': {'perfil': manifest['perfil'], 'features': FEATURES_2026, 'perfiles': profiles,
            'desarrollo': len(manifest['particion']['desarrollo']),
            'reserva': len(manifest['particion']['holdout_reservado']),
            'fuente': 'Google Play Store App Dataset 2026 · cohorte USD',
            'url': 'https://www.kaggle.com/datasets/abhijitdalal26/google-play-store-app-dataset-2026'},
        'evaluacion': {'final': final, 'seleccion': comparisons, 'matriz': matrix,
            'rating_tramos': registros(final_dir/'rating_por_tramos.csv'),
            'reporte_clases': registros(final_dir/'reporte_clasificacion.csv', 'clase')[:3],
            'importancia': {task: registros(final_dir/f'importancia_permutacion_{task}.csv')
                           for task in ['regresion', 'clasificacion']},
            'probabilidades': registros(final_dir/'probabilidades_por_intervalos.csv'),
            'historico_2018': {'alcance': 'Referencia v2 previamente verificada; conjunto histórico usado en selección. No es prueba independiente.',
                'regresion': {'MAE': .3783, 'RMSE': .5433, 'R2': .0415},
                'clasificacion': {'Accuracy': .5813, 'F1_Weighted': .5413, 'F1_Macro': .5109}}},
        'procedencia': {'datos_preparados_sha256': manifest['datos_preparados_sha256'],
            'protocolo_sha256': final['protocolo_sha256'],
            'archivos_finales_sha256': {p.name: sha256(p) for p in final_dir.iterdir() if p.is_file()}}}


def guardar(payload, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(text, encoding='utf-8'); temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', required=True, type=Path)
    parser.add_argument('--selection', required=True, type=Path)
    args = parser.parse_args()
    try:
        payload = construir(args.prepared, args.selection)
        path = ROOT/'app'/'data'/'paneles_2026.json'
        guardar(payload, path)
        print(f'Paneles preparados: {payload["dataset"]["perfiles"][0]["apps"]} apps. Sin entrenar ni predecir.')
        print(f'Archivo agregado: {path}')
    except (ValueError, KeyError, FileNotFoundError, AssertionError) as exc:
        parser.exit(1, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
