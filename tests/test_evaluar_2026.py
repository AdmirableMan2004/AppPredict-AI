"""Evaluacion final con datos sinteticos; nunca abre la reserva del proyecto."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluar_2026 as evaluator
import entrenar_2026 as runner
import entrenar_v3 as motor
from modelos_boosting import BoostingRegressor, verificar_dependencias
from preparar_2026 import FEATURES_2026, CAT_2026, NUM_2026, sha256
from test_entrenar_2026 import escribir_preparacion


class Evaluacion2026Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.fixture.cleanup)
        cls.source = Path(cls.fixture.name)
        prep = cls.source / 'prep'
        selection = cls.source / 'selection'; selection.mkdir()
        escribir_preparacion(prep)
        df, pm, data_sha = runner.cargar_preparacion(prep)
        dev, test = runner.reservar_particion(df)
        candidates = {'regresion': {'XGBoost sintetico': BoostingRegressor(backend='xgboost',
            loss='absolute_error', n_estimators=8, max_depth=2)},
            'clasificacion': {'Extra Trees sintetico': ExtraTreesClassifier(n_estimators=10,
                max_depth=3, class_weight='balanced', random_state=42, n_jobs=1)}}
        tasks = {}
        with contextlib.redirect_stdout(io.StringIO()), threadpool_limits(limits=1):
            for task in evaluator.TASKS:
                tasks[task] = runner.seleccionar_tarea(df, dev, task, candidates[task], 5, 1, 1, selection,
                    extra_spaces={name: {} for name in candidates[task]})
        versions = evaluator.versiones_actuales(verificar_dependencias())
        manifest = {'estado': 'seleccionado_sin_evaluar_holdout', 'modo': 'seleccion',
            'perfil': '2026_usd_6_entradas', 'semilla': 42, 'versiones': versions,
            'datos_preparados_sha256': data_sha, 'preparacion_json_sha256': sha256(prep/'preparacion.json'),
            'fuentes_sha256': pm['fuentes_sha256'], 'features': FEATURES_2026,
            'categoricas': CAT_2026, 'numericas': NUM_2026,
            'particion': {'desarrollo': dev, 'holdout_reservado': test},
            'codigo_sha256': {name: sha256(evaluator.ROOT / name) for name in
                             ['entrenar_2026.py', 'entrenar_v3.py', 'modelos_boosting.py']}}
        scores = {'modo': 'seleccion', 'perfil': manifest['perfil'], 'folds_seleccion': 5,
                  'evaluacion_holdout': 'pendiente', 'tareas': tasks}
        motor.guardar_json(selection/'ejecucion.json', manifest)
        motor.guardar_json(selection/'metricas_seleccion.json', scores)
        motor.guardar_json(cls.source/'protocol.json', evaluator.construir_protocolo(selection))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        shutil.copytree(self.source, self.base, dirs_exist_ok=True)
        self.selection, self.prep = self.base/'selection', self.base/'prep'
        self.protocol = self.base/'protocol.json'
        self.registry = self.base/'registry'
        self.out = self.selection/'evaluacion_final_2026'

    def ejecutar(self, check=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return evaluator.ejecutar(self.selection, self.prep, self.protocol, check, self.registry)

    def recongelar_fixture(self):
        motor.guardar_json(self.protocol, evaluator.construir_protocolo(self.selection))

    def test_check_only_no_predice_ni_ajusta_ni_abre_registro(self):
        with patch.object(Pipeline, 'predict', side_effect=AssertionError('No predecir')), \
             patch.object(Pipeline, 'fit', side_effect=AssertionError('No entrenar')):
            self.assertIsNone(self.ejecutar(check=True))
        self.assertFalse(self.registry.exists())
        self.assertFalse(self.out.exists())

    def test_rechaza_datos_modelo_y_manifiesto_alterados_antes_de_cargar(self):
        for path in [self.prep/'apps_preparadas.csv', self.selection/'candidato_rating_2026.joblib',
                     self.selection/'ejecucion.json']:
            original = path.read_bytes()
            path.write_bytes(original + b' ')
            with self.subTest(path=path.name), patch.object(joblib, 'load', side_effect=AssertionError('No cargar')):
                with self.assertRaises(ValueError): self.ejecutar(check=True)
            path.write_bytes(original)

    def test_rechaza_versiones_antes_de_deserializar(self):
        actual = evaluator.versiones_actuales({'catboost': '', 'xgboost': ''})
        actual['sklearn'] = '0.0.0'
        with patch.object(evaluator, 'versiones_actuales', return_value=actual), \
             patch.object(joblib, 'load', side_effect=AssertionError('No cargar')):
            with self.assertRaisesRegex(ValueError, 'Version incompatible'): self.ejecutar(check=True)

    def test_rechaza_particion_y_codigo_incoherentes(self):
        path = self.selection/'ejecucion.json'; original = evaluator.leer_json(path)
        for kind in ['particion', 'codigo']:
            manifest = json.loads(json.dumps(original))
            if kind == 'particion':
                a, b = manifest['particion']['desarrollo'], manifest['particion']['holdout_reservado']
                a[0], b[0] = b[0], a[0]
            else:
                manifest['codigo_sha256']['entrenar_2026.py'] = '0'*64
            motor.guardar_json(path, manifest); self.recongelar_fixture()
            with self.subTest(kind=kind), self.assertRaises(ValueError): self.ejecutar(check=True)

    def test_evaluacion_solo_reserva_referencias_solo_desarrollo_sin_refit(self):
        df, _, _ = runner.cargar_preparacion(self.prep)
        dev, test = runner.reservar_particion(df)
        with patch.object(Pipeline, 'fit', side_effect=AssertionError('Candidato no se reajusta')):
            result = self.ejecutar()
        for task in evaluator.TASKS:
            pred = pd.read_csv(self.out/f'predicciones_{task}.csv')
            _, yt = runner.datos_tarea(df, test, task)
            self.assertEqual(set(pred.App_ID), set(yt.index))
            self.assertFalse(set(pred.App_ID) & set(dev))
            self.assertFalse(pred.App_ID.duplicated().any())
        yr = runner.datos_tarea(df, dev, 'regresion')[1]
        refs = result['tareas']['regresion']['referencias']
        self.assertAlmostEqual(refs['mean']['constante_desarrollo'], yr.mean())
        self.assertAlmostEqual(refs['median']['constante_desarrollo'], yr.median())
        for task, filename in [('regresion', 'candidato_rating_2026.joblib'),
                               ('clasificacion', 'candidato_popularidad_2026.joblib')]:
            self.assertEqual(sha256(self.selection/filename), sha256(self.source/'selection'/filename))
        self.assertTrue((self.out/'matriz_confusion.png').is_file())
        self.assertTrue((self.out/'rating_real_predicho.png').is_file())

    def test_metricas_reproducibles_orden_de_clases_y_probabilidades(self):
        result = self.ejecutar()
        c = pd.read_csv(self.out/'predicciones_clasificacion.csv')
        p = c[[f'prob_{label}' for label in evaluator.LABELS]].to_numpy()
        np.testing.assert_allclose(p.sum(axis=1), 1)
        scores = evaluator.metricas_clasificacion(c.real, c.predicha, p)
        for key, value in scores.items(): self.assertAlmostEqual(value, result['tareas']['clasificacion']['candidato'][key])
        matrix = pd.read_csv(self.out/'matriz_confusion.csv', index_col=0)
        self.assertEqual(matrix.index.tolist(), evaluator.LABELS)
        self.assertEqual(matrix.columns.tolist(), evaluator.LABELS)
        self.assertEqual(matrix.to_numpy().sum(), len(c))
        report = pd.read_csv(self.out/'reporte_clasificacion.csv', index_col=0)
        for label in evaluator.LABELS:
            self.assertEqual(int(report.loc[label, 'support']), int(c.real.eq(label).sum()))
        r = pd.read_csv(self.out/'predicciones_regresion.csv')
        recomputed = evaluator.metricas_regresion(r.real, r.predicha_original)
        self.assertEqual(set(recomputed), {'MAE', 'RMSE', 'R2'})
        self.assertAlmostEqual(recomputed['MAE'], result['tareas']['regresion']['candidato']['MAE'])

    def test_formulas_logloss_brier_y_recorte(self):
        # Orden de columnas Baja, Media, Alta; no alfabetico.
        p = np.array([[.8, .1, .1], [.2, .7, .1], [.05, .05, .9]])
        y = np.array(evaluator.LABELS)
        scores = evaluator.metricas_clasificacion(y, y, p)
        self.assertAlmostEqual(scores['LogLoss'], -np.log([.8, .7, .9]).mean())
        self.assertAlmostEqual(scores['Brier_multiclase'], np.sum((p-np.eye(3))**2, axis=1).mean())
        self.assertEqual(evaluator.metricas_regresion([1, 5], [-2, 9])['MAE'], 0)

    def test_repeticion_reutiliza_resultados_y_bloquea_otro_protocolo(self):
        first = self.ejecutar()
        with patch.object(Pipeline, 'predict', side_effect=AssertionError('No repetir predicciones')):
            self.assertEqual(self.ejecutar(), first)
        manifest_path = self.selection/'ejecucion.json'
        manifest = evaluator.leer_json(manifest_path); manifest['nota_fixture'] = 'otro protocolo'
        motor.guardar_json(manifest_path, manifest); self.recongelar_fixture()
        with self.assertRaisesRegex(ValueError, 'otro protocolo'): self.ejecutar()

    def test_cache_alterada_se_rechaza(self):
        self.ejecutar()
        with (self.out/'predicciones_regresion.csv').open('a') as handle: handle.write('alterado')
        with self.assertRaisesRegex(ValueError, 'modificado'): self.ejecutar()

    def test_cli_check_only(self):
        proc = subprocess.run([sys.executable, str(Path(evaluator.__file__).resolve()),
            '--selection', str(self.selection), '--prepared', str(self.prep),
            '--protocol', str(self.protocol), '--check-only'], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('Holdout sin evaluar', proc.stdout)
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
