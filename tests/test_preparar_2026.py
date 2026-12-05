import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preparar_2026 import preparar_apps, auditar_relaciones, FEATURES_2026


def ejemplo():
    return pd.DataFrame({
        'app_id': ['paquete.a', 'paquete.b', 'paquete.c', 'paquete.d'],
        'title': ['Mismo nombre', 'Mismo nombre', 'Otro', 'Otro mas'],
        'genre_id': ['EDUCATION'] * 4, 'content_rating': ['Everyone'] * 4,
        'free': [True, True, True, False], 'price': [0.0, 0.0, 0.0, 25.0],
        'currency': ['USD', 'USD', 'USD', 'INR'],
        'contains_ads': [True, False, True, False],
        'in_app_purchases': [False, True, False, False],
        'score': [4.2, 0, np.nan, 4.0], 'ratings': [100, 0, np.nan, 10],
        'installs': ['9,999+', '10,000+', '100,000+', '100,001+'],
        'min_installs': [9999, 10000, 100000, 100001],
        'scraped_at': ['2026-05-05 12:00:00+00:00'] * 4,
    })


class Preparacion2026Test(unittest.TestCase):
    def test_rating_cero_y_ausente_no_se_imputan(self):
        frame, audit = preparar_apps(ejemplo())
        self.assertEqual(frame.Rating.notna().sum(), 1)
        self.assertTrue(frame.Rating.iloc[1:].isna().all())
        self.assertEqual(audit['score_cero_usd'], 1)
        self.assertEqual(audit['score_ausente_usd'], 1)
        self.assertFalse(set(FEATURES_2026) & {'Rating', 'Installs', 'App_ID', 'ratings', 'reviews'})

    def test_umbrales_se_conservan_y_no_se_mezclan_monedas(self):
        raw = ejemplo()
        frame, audit = preparar_apps(raw)
        self.assertEqual(frame.Popularity_Class.tolist(), ['Baja', 'Media', 'Media'])
        self.assertEqual(audit['excluidas_por_moneda_no_usd_o_ausente'], 1)
        raw.loc[3, 'currency'] = 'USD'
        raw.loc[3, 'price'] = 1.99
        frame, _ = preparar_apps(raw)
        self.assertEqual(frame.Popularity_Class.iloc[3], 'Alta')
        self.assertEqual(frame.Type.iloc[3], 'Paid')

    def test_identidad_por_paquete_y_no_por_titulo(self):
        raw = ejemplo()
        frame, _ = preparar_apps(raw)
        self.assertEqual(frame.App.eq('Mismo nombre').sum(), 2)
        self.assertFalse(frame.App_ID.duplicated().any())
        raw.loc[1, 'app_id'] = raw.loc[0, 'app_id']
        with self.assertRaises(ValueError):
            preparar_apps(raw)

    def test_booleanos_precio_y_objetivos_invalidos_se_rechazan(self):
        for col, value in [('contains_ads', 'desconocido'), ('price', -1),
                           ('min_installs', -1), ('min_installs', 1.5),
                           ('installs', 'no disponible'), ('score', 6)]:
            raw = ejemplo().astype(object)
            raw.loc[0, col] = value
            with self.subTest(col=col, value=value), self.assertRaises(ValueError):
                preparar_apps(raw)

    def test_no_se_inventan_size_android_ni_genres(self):
        frame, _ = preparar_apps(ejemplo())
        self.assertEqual(len(FEATURES_2026), 6)
        self.assertFalse(set(frame) & {'Size_MB', 'Min_Android_Ver', 'Genres'})
        self.assertEqual(frame.Ad_Supported.tolist(), [1, 0, 1])
        self.assertEqual(frame.In_App_Purchases.tolist(), [0, 1, 0])

    def test_paises_y_descubrimiento_son_auditoria_sin_inflar_apps(self):
        raw = ejemplo()
        countries = pd.DataFrame({
            'app_id': ['paquete.a', 'paquete.a', 'paquete.a', 'huerfana'],
            'country': ['us', 'in', 'us', 'br'],
            'scrape_date': ['2026-05-05'] * 4,
            'scraped_at': ['2026-05-05 12:00:00+00:00'] * 4})
        signals = pd.DataFrame({'app_id': ['paquete.a', 'extra'],
                               'source': ['search', 'chart_page'],
                               'discovered_at': ['2026-05-04 12:00:00+00:00'] * 2})
        audit = auditar_relaciones(raw, countries, signals)
        self.assertEqual(audit['observaciones_repetidas_app_pais'], 1)
        self.assertEqual(audit['duplicados_app_pais_fecha'], 1)
        self.assertEqual(audit['apps_pais_sin_app_base'], 1)
        self.assertEqual(audit['apps_descubrimiento_sin_app_base'], 1)
        frame, _ = preparar_apps(raw)
        self.assertEqual(len(frame), 3)


if __name__ == '__main__':
    unittest.main()
