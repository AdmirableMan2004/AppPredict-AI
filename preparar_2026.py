"""Audita y prepara el experimento 2026. No entrena ni modifica AppPredict v2/v3."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CAT_2026 = ['Category', 'Content Rating', 'Type']
NUM_2026 = ['Price', 'Ad_Supported', 'In_App_Purchases']
FEATURES_2026 = CAT_2026 + NUM_2026
RAW_REQUIRED = ['app_id', 'title', 'genre_id', 'content_rating', 'free', 'price',
                'currency', 'contains_ads', 'in_app_purchases', 'score', 'ratings',
                'installs', 'min_installs', 'scraped_at']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def booleanos(series, name):
    values = series.astype('string').str.strip().str.lower()
    if not values.isin(['true', 'false']).all():
        raise ValueError(f'{name}: booleanos ausentes o desconocidos; no se rellenan con False.')
    return values.eq('true').astype(bool)


def rango_fechas(series):
    values = pd.to_datetime(series, errors='coerce', utc=True)
    return {'min_utc': values.min().isoformat() if values.notna().any() else None,
            'max_utc': values.max().isoformat() if values.notna().any() else None,
            'invalidas': int(values.isna().sum())}


def preparar_apps(raw):
    if missing := set(RAW_REQUIRED).difference(raw.columns):
        raise ValueError(f'Faltan columnas de apps.csv: {sorted(missing)}')
    data = raw.copy()
    ids = data.app_id.astype('string').str.strip()
    if ids.isna().any() or ids.eq('').any() or ids.duplicated().any():
        raise ValueError('app_id debe identificar una sola fila por aplicacion. Revisar duplicados.')
    data['app_id'] = ids
    # Cohorte definida antes del entrenamiento: precios denominados en USD.
    # La moneda no identifica por si sola el pais de la observacion.
    currencies = data.currency.astype('string').str.strip().str.upper()
    data = data[currencies.eq('USD').fillna(False)].copy()
    if data.empty:
        raise ValueError('No hay aplicaciones con moneda USD.')
    for col in ['genre_id', 'content_rating', 'title']:
        values = data[col].astype('string').str.strip()
        if values.isna().any() or values.eq('').any():
            raise ValueError(f'{col}: valores vacios; revisar origen.')
        data[col] = values
    for col in ['price', 'min_installs', 'score', 'ratings']:
        original = data[col]
        parsed = pd.to_numeric(original, errors='coerce')
        if (original.notna() & parsed.isna()).any() or np.isinf(parsed.dropna()).any():
            raise ValueError(f'{col}: valor no numerico o infinito.')
        data[col] = parsed
    free = booleanos(data.free, 'free')
    ads = booleanos(data.contains_ads, 'contains_ads')
    iap = booleanos(data.in_app_purchases, 'in_app_purchases')
    if (data.price.isna().any() or (data.price < 0).any()
            or (free & data.price.ne(0)).any() or (~free & data.price.le(0)).any()):
        raise ValueError('Precio/tipo incoherente dentro de la cohorte USD.')
    installs = data.min_installs
    if (installs.isna().any() or installs.lt(0).any() or installs.mod(1).ne(0).any()):
        raise ValueError('Instalaciones invalidas; no se crean etiquetas para esas filas.')
    parsed_band = pd.to_numeric(data.installs.astype('string').str.replace(r'[+,]', '', regex=True), errors='coerce')
    if parsed_band.isna().any() or not np.array_equal(parsed_band.to_numpy(), installs.to_numpy()):
        raise ValueError('installs y min_installs no coinciden.')
    score = data.score
    if (score.notna() & ~score.eq(0) & ~score.between(1, 5)).any():
        raise ValueError('Hay ratings observados fuera de 1 a 5.')
    valid_rating = score.between(1, 5) & data.ratings.gt(0)
    # No se imputa ni se sustituye la variable objetivo.
    frame = pd.DataFrame({
        'Source_Row': data.index,
        'App_ID': data.app_id,
        'App': data.title,
        'Category': data.genre_id,
        'Content Rating': data.content_rating,
        'Type': np.where(free, 'Free', 'Paid'),
        'Price': data.price,
        'Ad_Supported': ads.astype(int),
        'In_App_Purchases': iap.astype(int),
        'Rating': score.where(valid_rating, np.nan),
        'Installs': installs.astype('int64'),
        'Popularity_Class': np.select([installs < 10000, installs <= 100000],
                                      ['Baja', 'Media'], default='Alta'),
        'Scraped_At': data.scraped_at,
    }).reset_index(drop=True)
    audit = {
        'apps_originales': int(len(raw)), 'apps_usd': int(len(frame)),
        'excluidas_por_moneda_no_usd_o_ausente': int(len(raw) - len(frame)),
        'rating_valido_usd': int(frame.Rating.notna().sum()),
        'rating_ausente_usd': int(frame.Rating.isna().sum()),
        'score_cero_usd': int(score.eq(0).sum()),
        'score_ausente_usd': int(score.isna().sum()),
        'score_1a5_sin_conteo_positivo_usd': int((score.between(1, 5) & ~data.ratings.gt(0)).sum()),
        'clases_usd': {k: int(v) for k, v in frame.Popularity_Class.value_counts().items()},
        'fechas_apps': rango_fechas(raw.scraped_at),
        'nulos_features': {key: int(frame[key].isna().sum()) for key in FEATURES_2026},
        'columnas_sin_datos': [col for col in raw if raw[col].isna().all()],
        'identidad': 'app_id, no title',
        'cohorte': 'apps.csv con currency=USD; no equivale a seleccionar el pais US',
        'uso_tablas_paises': 'Solo auditoria; no se unen ni se suman como apps independientes',
    }
    return frame, audit


def auditar_relaciones(apps, countries, signals):
    for name, table, columns in [('app_country_stats', countries, ['app_id', 'country', 'scrape_date', 'scraped_at']),
                                 ('discovery_signals', signals, ['app_id', 'source', 'discovered_at'])]:
        if missing := set(columns).difference(table.columns):
            raise ValueError(f'{name}: faltan {sorted(missing)}')
    app_ids = set(apps.app_id)
    return {
        'filas_apps': int(len(apps)), 'filas_paises': int(len(countries)),
        'filas_descubrimiento': int(len(signals)),
        'apps_id_unicos': int(apps.app_id.nunique()),
        'titulos_duplicados': int(apps.title.duplicated().sum()),
        'paises': {str(k): int(v) for k, v in countries.country.value_counts().items()},
        'duplicados_app_pais_fecha': int(countries.duplicated(['app_id', 'country', 'scrape_date']).sum()),
        'observaciones_repetidas_app_pais': int(countries.duplicated(['app_id', 'country']).sum()),
        'apps_sin_fila_pais': len(app_ids - set(countries.app_id)),
        'apps_pais_sin_app_base': len(set(countries.app_id) - app_ids),
        'apps_descubrimiento_sin_app_base': len(set(signals.app_id) - app_ids),
        'fechas_paises': rango_fechas(countries.scraped_at),
        'fechas_descubrimiento': rango_fechas(signals.discovered_at),
        'origen_descubrimiento': {str(k): int(v) for k, v in signals.source.value_counts().items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'dataset' / '2026_original',
                        help='Carpeta con apps.csv, app_country_stats.csv y discovery_signals.csv')
    args = parser.parse_args()
    paths = {name: args.source / name for name in ['apps.csv', 'app_country_stats.csv', 'discovery_signals.csv']}
    if missing := [str(p) for p in paths.values() if not p.is_file()]:
        parser.error(f'Faltan archivos: {missing}')
    raw = {name: pd.read_csv(path, low_memory=False) for name, path in paths.items()}
    frame, audit = preparar_apps(raw['apps.csv'])
    audit['relaciones'] = auditar_relaciones(raw['apps.csv'], raw['app_country_stats.csv'], raw['discovery_signals.csv'])
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'experiments' / 'v3_2026' / f'preparacion_{timestamp}_{uuid4().hex[:8]}'
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        'estado': 'preparado_sin_entrenar', 'perfil': '2026_usd_6_entradas',
        'fuentes_sha256': {name: sha256(path) for name, path in paths.items()},
        'script_sha256': sha256(Path(__file__)), 'features_categoricas': CAT_2026,
        'features_numericas': NUM_2026, 'features': FEATURES_2026,
        'identificador': 'App_ID', 'objetivos': ['Rating', 'Popularity_Class'],
        'umbrales': {'Baja': '<10000', 'Media': '10000 a 100000 inclusive', 'Alta': '>100000'},
        'limitaciones': ['No usar con los modelos 2018 de siete entradas.',
                        'No es prueba independiente de apps ineditas.',
                        'Tamanos y versiones Android ausentes; no se inventan.',
                        'No hay metricas predictivas de 2026 todavia.'],
        'auditoria': audit,
    }
    frame.to_csv(out / 'apps_preparadas.csv', index=False)
    frame.dropna(subset=['Rating']).to_csv(out / 'regresion.csv', index=False)
    frame.dropna(subset=['Popularity_Class']).to_csv(out / 'clasificacion.csv', index=False)
    (out / 'preparacion.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Apps originales: {len(raw["apps.csv"])} | cohorte USD: {len(frame)}')
    print(f'Regresion con rating observado: {frame.Rating.notna().sum()} | clasificacion: {len(frame)}')
    print('Popularidad:\n' + frame.Popularity_Class.value_counts().to_string())
    print('Entradas 2026: ' + ', '.join(FEATURES_2026))
    print('Estado: datos preparados; ningun modelo entrenado.')
    print(f'Archivos guardados en: {out.resolve()}')


if __name__ == '__main__':
    main()
