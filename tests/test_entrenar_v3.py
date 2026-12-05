"""Pruebas del protocolo, sin ejecutar el entrenamiento completo."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_validate
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import entrenar_v3 as v3


def raw_frame():
    n = 90
    return pd.DataFrame({
        'App': [f'app_{i}' for i in range(n)],
        'Category': ['EDUCATION', 'TOOLS', 'GAME'] * 30,
        'Genres': ['Education', 'Tools', 'Action'] * 30,
        'Content Rating': ['Everyone'] * n,
        'Type': ['Free'] * n, 'Price': ['0'] * n,
        'Size': ['10M', '512k', 'Varies with device'] * 30,
        'Android Ver': ['4.0.3 and up', '5.0 and up', 'Varies with device'] * 30,
        'Installs': ['1,000+', '10,000+', '1,000,000+'] * 30,
        'Rating': [3.0, 4.0, 4.5] * 30})


class ProtocoloTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def prepare(self, raw=None):
        path = self.path / 'raw.csv'
        (raw if raw is not None else raw_frame()).to_csv(path, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            return v3.preparar_datos(path)

    def test_umbrales_y_nulos_sin_imputar(self):
        raw = raw_frame()
        raw.loc[:5, 'Installs'] = ['9,999+', '10,000+', '100,000+', '100,001+', '0+', '1,000,000+']
        raw.loc[0, 'Rating'] = np.nan
        df = self.prepare(raw)
        self.assertEqual(df.Popularity_Class.iloc[:6].tolist(), ['Baja', 'Media', 'Media', 'Alta', 'Baja', 'Alta'])
        self.assertTrue(pd.isna(df.Rating.iloc[0]))
        self.assertTrue(pd.isna(df.Size_MB.iloc[2]))
        self.assertEqual(df.Size_MB.iloc[1], 0.5)
        self.assertEqual(df.Min_Android_Ver.iloc[0], 4.0)
        self.assertTrue(pd.isna(df.Min_Android_Ver.iloc[2]))
        self.assertFalse(set(v3.FEATURES) & {'Rating', 'Installs', 'Reviews', 'App'})

    def test_duplicados_e_invalida(self):
        raw = raw_frame()
        raw = pd.concat([raw, raw.iloc[[0]].assign(Rating=1), raw.iloc[[1]].assign(App='rota', Rating=19)])
        df = self.prepare(raw)
        self.assertEqual(len(df), 90)
        self.assertEqual(df.loc[0, 'Rating'], 3)
        self.assertEqual(df.attrs['auditoria']['duplicados_app_eliminados'], 1)
        self.assertEqual(df.attrs['auditoria']['filas_rating_invalido'], 1)

    def test_descargas_invalidas_no_crean_etiqueta(self):
        for value in ['desconocido', '-1', '1.5', 'inf']:
            with self.subTest(value=value):
                raw = raw_frame()
                raw.loc[0, 'Installs'] = value
                with self.assertRaises(ValueError):
                    self.prepare(raw)

    def test_precios_y_formatos_invalidos(self):
        for col, value in [('Price', '-1'), ('Size', '25GB'), ('Android Ver', 'ABC')]:
            raw = raw_frame()
            raw.loc[0, col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                self.prepare(raw)

    def test_particiones_disjuntas_reproducibles(self):
        df = self.prepare()
        one, two = v3.particiones(df), v3.particiones(df)
        for task in one:
            Xtr, Xhist, ytr, yhist = one[task]
            self.assertFalse(set(Xtr.index) & set(Xhist.index))
            self.assertEqual(len(Xtr) + len(Xhist), len(df))
            self.assertEqual(Xtr.index.tolist(), two[task][0].index.tolist())
            for a, b in v3.splitter(task, 5).split(Xtr, ytr):
                self.assertFalse(set(Xtr.index[a]) & set(Xtr.index[b]))
                self.assertFalse(set(Xtr.index[a]) & set(Xhist.index))

    def test_imputacion_aprende_solo_del_fold(self):
        df = self.prepare()
        X = df[v3.FEATURES].iloc[:6].copy()
        X['Size_MB'] = [1, 3, np.nan, 100, 300, np.nan]
        y = df.Rating.iloc[:6]
        cv = [(np.array([0, 1, 2]), np.array([3, 4, 5])),
              (np.array([3, 4, 5]), np.array([0, 1, 2]))]
        res = cross_validate(v3.pipeline(DummyRegressor()), X, y, cv=cv, return_estimator=True)
        medians = [p.named_steps['preprocessor'].named_transformers_['num'].named_steps['imputer'].statistics_[1]
                   for p in res['estimator']]
        self.assertEqual(medians, [2, 200])

    def test_reporte_orden_y_probabilidades(self):
        df = self.prepare()
        X, y = df[v3.FEATURES], df.Popularity_Class
        model = v3.pipeline(DummyClassifier(strategy='most_frequent')).fit(X, y)
        v3.exportar_predicciones(model, X, y, 'clasificacion', self.path, 'historico')
        matrix = pd.read_csv(self.path / 'historico_matriz_confusion.csv', index_col=0)
        self.assertEqual(matrix.index.tolist(), v3.LABELS)
        self.assertEqual(matrix.columns.tolist(), v3.LABELS)
        pred = pd.read_csv(self.path / 'historico_predicciones_clasificacion.csv')
        for label, probs in zip(model.classes_, model.predict_proba(X).T):
            np.testing.assert_allclose(pred['prob_' + label], probs)

    def test_todas_las_familias_y_grillas_ejecutan(self):
        df = self.prepare()
        for task, models in zip(['regresion', 'clasificacion'], v3.candidatos(False)):
            X = df[v3.FEATURES]
            y = df.Rating if task == 'regresion' else df.Popularity_Class
            grid, names = v3.grid_candidatos(models, task, 3)
            self.assertEqual(set(names), set(models))
            # Configuracion base y todas las variantes realmente admiten sus parametros.
            for point in grid:
                params = {k: value[0] for k, value in point.items()}
                pipe = v3.pipeline(DummyRegressor()).set_params(**params)
                with threadpool_limits(limits=1):
                    pipe.fit(X, y)
                self.assertEqual(len(pipe.predict(X.iloc[:2])), 2)

    def test_scorers_y_permutacion_con_clases_texto(self):
        df = self.prepare()
        X, y = df[v3.FEATURES], df.Popularity_Class
        model = v3.pipeline(DummyClassifier(strategy='most_frequent')).fit(X, y)
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='.*pos_label.*', category=UserWarning)
            for metric, scorer in v3.scoring_for('clasificacion').items():
                if callable(scorer):
                    expected = v3.f1_score(y, model.predict(X), labels=v3.LABELS,
                        average='macro' if metric == 'F1_Macro' else 'weighted', zero_division=0)
                    self.assertAlmostEqual(scorer(model, X, y), expected)
            importance = permutation_importance(model, X, y,
                scoring=v3.scoring_for('clasificacion')['F1_Macro'], n_repeats=2, random_state=42)
        self.assertEqual(importance.importances_mean.shape, (7,))

    def test_joblib_portable_sin_importar_script(self):
        df = self.prepare()
        pipe = v3.pipeline(Ridge()).fit(df[v3.FEATURES], df.Rating)
        artifact = self.path / 'candidate.joblib'
        joblib.dump(pipe, artifact)
        Xpath = self.path / 'X.csv'
        df[v3.FEATURES].iloc[:2].to_csv(Xpath, index=False)
        proc = subprocess.run([sys.executable, '-c',
            'import joblib,pandas as pd,sys; m=joblib.load(sys.argv[1]); print(len(m.predict(pd.read_csv(sys.argv[2]))))',
            str(artifact), str(Xpath)], cwd=self.path, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), '2')

    def test_cli_regresion_no_entrena_clasificacion(self):
        raw = self.path / 'raw.csv'
        raw_frame().to_csv(raw, index=False)
        destination = self.path / 'experimentos'
        script = Path(v3.__file__).resolve()
        proc = subprocess.run([sys.executable, str(script), '--quick', '--task', 'regresion',
                               '--jobs', '1', '--data', str(raw), '--output-root', str(destination)],
                               capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        runs = list(destination.glob('quick_*'))
        self.assertEqual(len(runs), 1)
        self.assertTrue((runs[0] / 'candidato_rating.joblib').is_file())
        self.assertFalse((runs[0] / 'candidato_popularidad.joblib').exists())
        metrics = json.loads((runs[0] / 'metricas.json').read_text())
        manifest = json.loads((runs[0] / 'ejecucion.json').read_text())
        self.assertIn('regresion', metrics)
        self.assertNotIn('clasificacion', metrics)
        self.assertEqual(set(manifest['particiones']), {'regresion'})
        self.assertEqual(manifest['estado'], 'completado')

    def test_cv_anidada_aisla_seleccion(self):
        df = self.prepare()
        X, _, y, _ = v3.particiones(df)['regresion']
        with contextlib.redirect_stdout(io.StringIO()), threadpool_limits(limits=1):
            v3.evaluacion_anidada({'Referencia media': DummyRegressor(), 'Ridge': Ridge()},
                                 X, y, 'regresion', 2, 2, 1, self.path)
        outer = json.loads((self.path / 'anidada_regresion_particiones.json').read_text())
        for fold in outer:
            inner = json.loads((self.path / f'nested_regresion_{fold["fold"]}' / 'folds_regresion.json').read_text())
            for part in inner:
                self.assertFalse(set(part['entrenamiento']) & set(fold['validacion']))
                self.assertFalse(set(part['validacion']) & set(fold['validacion']))
                self.assertEqual(set(part['entrenamiento']) | set(part['validacion']), set(fold['train']))
        pred = pd.read_csv(self.path / 'anidada_regresion_predicciones.csv')
        self.assertEqual(set(pred.source_row), set(X.index))
        self.assertFalse(pred.source_row.duplicated().any())


if __name__ == '__main__':
    unittest.main()
