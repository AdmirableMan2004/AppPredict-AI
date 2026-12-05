"""Pruebas del perfil 2026 y de la reserva por identidad de app."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import entrenar_2026 as runner
import entrenar_v3 as motor
from preparar_2026 import FEATURES_2026, CAT_2026, NUM_2026


def escribir_preparacion(path):
    path.mkdir(parents=True, exist_ok=True)
    n = 120
    df = pd.DataFrame({
        'App_ID': [f'paquete.app{i:03}' for i in range(n)],
        'App': ['Nombre compartido'] * n,
        'Category': ['EDUCATION', 'TOOLS', 'GAME_ACTION'] * 40,
        'Content Rating': ['Everyone'] * n,
        'Type': ['Free'] * n, 'Price': [0.0] * n,
        'Ad_Supported': [0, 1] * 60,
        'In_App_Purchases': [0, 1, 1] * 40,
        'Rating': [3.4, 4.1, 4.7, np.nan] * 30,
        'Installs': [1000, 10000, 1000000] * 40,
        'Popularity_Class': ['Baja', 'Media', 'Alta'] * 40,
    })
    df.to_csv(path / 'apps_preparadas.csv', index=False)
    manifest = {'estado': 'preparado_sin_entrenar', 'perfil': '2026_usd_6_entradas',
                'features': FEATURES_2026, 'fuentes_sha256': {'apps.csv': 'fixture'},
                'auditoria': {'apps_usd': len(df), 'rating_valido_usd': int(df.Rating.notna().sum())}}
    (path / 'preparacion.json').write_text(json.dumps(manifest))
    return df


class Entrenamiento2026Test(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.prep = self.base / 'prep'
        escribir_preparacion(self.prep)
        self.df, _, _ = runner.cargar_preparacion(self.prep)

    def test_perfiles_moderno_y_legacy_independientes(self):
        legacy = motor.pipeline(DummyRegressor())
        modern = motor.pipeline(DummyRegressor(), CAT_2026, NUM_2026)
        old_cols = legacy.named_steps['preprocessor'].transformers
        new_cols = modern.named_steps['preprocessor'].transformers
        self.assertEqual(old_cols[0][2], motor.NUM)
        self.assertEqual(old_cols[1][2], motor.CAT)
        self.assertEqual(new_cols[0][2], NUM_2026)
        self.assertEqual(new_cols[1][2], CAT_2026)
        self.assertNotIn('Size_MB', new_cols[0][2])
        with self.assertRaises(ValueError):
            motor.pipeline(DummyRegressor(), CAT_2026)

    def test_carga_rechaza_objetivos_y_perfiles_incoherentes(self):
        for col, value in [('Rating', 0), ('Ad_Supported', 2),
                           ('Popularity_Class', 'Alta'), ('App_ID', 'paquete.app001')]:
            data = escribir_preparacion(self.prep)
            data.loc[0, col] = value
            data.to_csv(self.prep / 'apps_preparadas.csv', index=False)
            with self.subTest(col=col), self.assertRaises(ValueError):
                runner.cargar_preparacion(self.prep)
        escribir_preparacion(self.prep)
        p = self.prep / 'preparacion.json'
        m = json.loads(p.read_text());m['features'] = motor.FEATURES
        p.write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            runner.cargar_preparacion(self.prep)

    def test_reserva_comun_disjunta_y_estable(self):
        dev, test = runner.reservar_particion(self.df)
        self.assertFalse(set(dev) & set(test))
        self.assertEqual(set(dev) | set(test), set(self.df.index))
        self.assertEqual((dev, test), runner.reservar_particion(self.df.sample(frac=1, random_state=10)))
        Xr, _ = runner.datos_tarea(self.df, dev, 'regresion')
        Xc, _ = runner.datos_tarea(self.df, dev, 'clasificacion')
        self.assertTrue(set(Xr.index).issubset(Xc.index))
        self.assertFalse(set(Xr.index) & set(test))
        self.assertFalse(set(Xc.index) & set(test))
        self.assertEqual(Xr.columns.tolist(), FEATURES_2026)

    def test_objetivos_y_categorias_holdout_no_intervienen_en_fit(self):
        df = self.df.copy()
        dev, test = runner.reservar_particion(df)
        expected_mean = df.loc[dev, 'Rating'].dropna().mean()
        df.loc[test, 'Rating'] = 1.0
        df.loc[test, 'Category'] = 'SOLO_HOLDOUT'
        out = self.base / 'search';out.mkdir()
        with contextlib.redirect_stdout(io.StringIO()), threadpool_limits(limits=1):
            result = runner.seleccionar_tarea(df, dev, 'regresion',
                {'Referencia media': DummyRegressor()}, 2, 1, 1, out)
        model = joblib.load(out / 'candidato_rating_2026.joblib')
        self.assertAlmostEqual(float(model.named_steps['model'].constant_.ravel()[0]), expected_mean)
        categories = model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder'].categories_
        self.assertFalse(any('SOLO_HOLDOUT' in values for values in categories))
        self.assertNotIn('test', result)
        self.assertNotIn('diagnostico_historico', result)

    def test_anidada_moderna_excluye_holdout_y_conserva_app_ids(self):
        dev, test = runner.reservar_particion(self.df)
        out = self.base / 'nested';out.mkdir()
        with contextlib.redirect_stdout(io.StringIO()), threadpool_limits(limits=1):
            runner.seleccionar_tarea(self.df, dev, 'clasificacion',
                {'Referencia mayoritaria': DummyClassifier(strategy='most_frequent'),
                 'Arbol de decision': DecisionTreeClassifier(max_depth=3, random_state=42)},
                2, 1, 1, out, nested=True)
        pred = pd.read_csv(out / 'anidada_clasificacion_predicciones.csv')
        self.assertEqual(set(pred.App_ID), set(dev))
        self.assertFalse(pred.App_ID.duplicated().any())
        self.assertFalse(set(pred.App_ID) & set(test))
        outer = json.loads((out / 'anidada_clasificacion_particiones.json').read_text())
        for fold in outer:
            inside = json.loads((out / f'nested_clasificacion_{fold["fold"]}' / 'folds_clasificacion.json').read_text())
            for item in inside:
                self.assertTrue(set(item['entrenamiento']).issubset(fold['train']))
                self.assertFalse(set(item['entrenamiento']) & set(fold['validacion']))
                self.assertFalse(set(item['validacion']) & set(test))
        matrix = pd.read_csv(out / 'desarrollo_anidado_matriz_confusion.csv', index_col=0)
        self.assertEqual(matrix.index.tolist(), motor.LABELS)
        self.assertEqual(matrix.to_numpy().sum(), len(dev))

    def test_cli_quick_paralelo_no_publica_resultados_del_holdout(self):
        target = self.base / 'runs'
        proc = subprocess.run([sys.executable, str(Path(runner.__file__).resolve()),
            '--prepared', str(self.prep), '--quick', '--jobs', '2', '--output-root', str(target)],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        runs = list(target.glob('quick_*'));self.assertEqual(len(runs), 1)
        manifest = json.loads((runs[0] / 'ejecucion.json').read_text())
        metrics = json.loads((runs[0] / 'metricas_seleccion.json').read_text())
        self.assertEqual(manifest['estado'], 'seleccionado_sin_evaluar_holdout')
        self.assertEqual(metrics['evaluacion_holdout'], 'pendiente')
        self.assertEqual(set(metrics['tareas']), {'regresion', 'clasificacion'})
        self.assertTrue((runs[0] / 'candidato_rating_2026.joblib').is_file())
        self.assertTrue((runs[0] / 'candidato_popularidad_2026.joblib').is_file())
        self.assertFalse(any('holdout' in p.name for p in runs[0].iterdir()))
        self.assertNotIn('pos_label', proc.stderr)


if __name__ == '__main__':
    unittest.main()
