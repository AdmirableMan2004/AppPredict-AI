import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_validate, StratifiedKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import entrenar_v3 as motor
import entrenar_2026 as runner
from modelos_boosting import BoostingClassifier, BoostingRegressor, ampliar_candidatos, verificar_dependencias
from preparar_2026 import CAT_2026, NUM_2026
from test_entrenar_2026 import escribir_preparacion


class BoostingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verificar_dependencias()  # Dependencias faltantes producen un error visible, no un skip.

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.prep = self.base / 'prep';escribir_preparacion(self.prep)
        self.df, _, _ = runner.cargar_preparacion(self.prep)
        self.dev, self.holdout = runner.reservar_particion(self.df)

    def test_clases_texto_probabilidades_y_tags_sklearn(self):
        X, y = runner.datos_tarea(self.df, self.dev, 'clasificacion')
        for backend in ['catboost', 'xgboost']:
            adapter = BoostingClassifier(backend=backend, n_estimators=8, max_depth=2)
            self.assertTrue(is_classifier(adapter))
            pipe = motor.pipeline(clone(adapter), CAT_2026, NUM_2026)
            with threadpool_limits(limits=1):pipe.fit(X, y)
            pred = pipe.predict(X)
            probabilities = pipe.predict_proba(X)
            self.assertEqual(set(pipe.classes_), {'Alta', 'Baja', 'Media'})
            self.assertEqual(probabilities.shape, (len(y), 3))
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_array_equal(pipe.classes_[probabilities.argmax(axis=1)], pred)

    def test_cuatro_regresores_y_criterio_mae(self):
        X, y = runner.datos_tarea(self.df, self.dev, 'regresion')
        for backend in ['catboost', 'xgboost']:
            for loss in ['absolute_error', 'squared_error']:
                adapter = BoostingRegressor(backend=backend, loss=loss, n_estimators=8, max_depth=2)
                self.assertTrue(is_regressor(adapter))
                model = motor.pipeline(clone(adapter), CAT_2026, NUM_2026)
                with threadpool_limits(limits=1):model.fit(X, y)
                self.assertTrue(np.isfinite(model.predict(X)).all())
                self.assertTrue(np.isfinite(motor.scoring_for('regresion')['MAE'](model, X, y)))

    def test_cv_con_etiquetas_originales_en_ambos_backends(self):
        X, y = runner.datos_tarea(self.df, self.dev, 'clasificacion')
        for backend in ['catboost', 'xgboost']:
            model = motor.pipeline(BoostingClassifier(backend=backend, n_estimators=8, max_depth=2), CAT_2026, NUM_2026)
            with threadpool_limits(limits=1):
                result = cross_validate(model, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=42),
                    scoring=motor.scoring_for('clasificacion'), return_estimator=True, error_score='raise')
            self.assertTrue(np.isfinite(result['test_F1_Macro']).all())
            for estimator in result['estimator']:
                predicted = estimator.predict(X)
                expected = f1_score(y, predicted, labels=motor.LABELS, average='macro', zero_division=0)
                self.assertAlmostEqual(motor.scoring_for('clasificacion')['F1_Macro'](estimator, X, y), expected)

    def test_presupuesto_y_parametros_de_todas_las_variantes(self):
        models, spaces = ampliar_candidatos(motor.candidatos(False))
        for task, pool, expected in [('regresion', models[0], 36), ('clasificacion', models[1], 23)]:
            grid, names = motor.grid_candidatos(pool, task, 3, spaces)
            self.assertEqual(len(grid), expected)
            for point in grid:
                params = {key: value[0] for key, value in point.items()}
                fitted = motor.pipeline(clone(next(iter(pool.values()))), CAT_2026, NUM_2026).set_params(**params)
                if isinstance(fitted.named_steps['model'], (BoostingClassifier, BoostingRegressor)):
                    clone(fitted)
            self.assertIn('CatBoost MAE' if task == 'regresion' else 'CatBoost', names)
            self.assertIn('XGBoost MAE' if task == 'regresion' else 'XGBoost', names)

    def test_joblib_carga_desde_otro_proceso_con_el_modulo(self):
        X = np.arange(180).reshape(60, 3) / 180
        y = np.array(['Alta', 'Media', 'Baja'] * 20)
        np.save(self.base / 'X.npy', X)
        for backend in ['catboost', 'xgboost']:
            with threadpool_limits(limits=1):
                model = BoostingClassifier(backend=backend, n_estimators=8, max_depth=2).fit(X, y)
            path = self.base / (backend + '.joblib');joblib.dump(model, path)
            env = os.environ.copy()
            env['PYTHONPATH'] = str(Path(runner.__file__).resolve().parent) + os.pathsep + env.get('PYTHONPATH', '')
            proc = subprocess.run([sys.executable, '-c',
                'import sys,json,joblib,numpy as np; m=joblib.load(sys.argv[1]); X=np.load(sys.argv[2]); print(json.dumps({"pred":m.predict(X).tolist(),"prob":m.predict_proba(X).tolist()}))',
                str(path), str(self.base / 'X.npy')], cwd=self.base, env=env, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            values = json.loads(proc.stdout)
            self.assertEqual(values['pred'], model.predict(X).tolist())
            np.testing.assert_allclose(values['prob'], model.predict_proba(X))

    def test_cli_extra_paralelo_preserva_reserva(self):
        out = self.base / 'runs'
        proc = subprocess.run([sys.executable, str(Path(runner.__file__).resolve()), '--prepared', str(self.prep),
            '--quick', '--boosting-extra', '--jobs', '2', '--output-root', str(out)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        run = next(out.glob('quick_*'))
        m = json.loads((run / 'ejecucion.json').read_text())
        self.assertEqual(m['estado'], 'seleccionado_sin_evaluar_holdout')
        self.assertEqual(m['particion']['desarrollo'], self.dev)
        self.assertEqual(m['particion']['holdout_reservado'], self.holdout)
        self.assertIn('catboost', m['versiones']);self.assertIn('xgboost', m['versiones'])
        self.assertTrue(m['evaluacion_holdout'].startswith('PENDIENTE'))
        reg = pd.read_csv(run / 'comparacion_regresion.csv')
        clf = pd.read_csv(run / 'comparacion_clasificacion.csv')
        self.assertIn('XGBoost MAE', reg.Modelo.tolist());self.assertIn('CatBoost', clf.Modelo.tolist())
        for task in ['regresion', 'clasificacion']:
            folds = json.loads((run / f'folds_{task}.json').read_text())
            for fold in folds:
                self.assertFalse(set(fold['entrenamiento']) & set(self.holdout))
                self.assertFalse(set(fold['validacion']) & set(self.holdout))

    def test_anidada_extra_propaga_espacios_sin_usar_reserva(self):
        models, spaces = ampliar_candidatos(motor.candidatos(True), quick=True)
        out = self.base / 'nested';out.mkdir()
        with contextlib.redirect_stdout(io.StringIO()), threadpool_limits(limits=1):
            result = runner.seleccionar_tarea(self.df, self.dev, 'clasificacion', models[1],
                2, 1, 1, out, nested=True, extra_spaces=spaces)
        self.assertEqual(result['anidada_desarrollo']['folds_externos'], 2)
        pred = pd.read_csv(out / 'anidada_clasificacion_predicciones.csv')
        self.assertEqual(set(pred.App_ID), set(self.dev))
        self.assertFalse(set(pred.App_ID) & set(self.holdout))


if __name__ == '__main__':
    unittest.main()
