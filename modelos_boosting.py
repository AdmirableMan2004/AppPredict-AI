"""Adaptadores sklearn para CatBoost/XGBoost; etiquetas de texto y pesos por fold."""
import importlib

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

VERSIONES_VERIFICADAS = {'catboost': '1.2.10', 'xgboost': '3.4.1'}


def _backend(name):
    if name not in VERSIONES_VERIFICADAS:
        raise ValueError('backend debe ser catboost o xgboost.')
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError('Faltan dependencias de boosting. Instala requirements-boosting-2026.txt en tu venv.') from exc


def verificar_dependencias():
    return {name: _backend(name).__version__ for name in VERSIONES_VERIFICADAS}


def _validar_predictores(estimator, X):
    check_is_fitted(estimator, 'is_fitted_')
    X = check_array(X, dtype=np.float64, ensure_all_finite=True)
    if X.shape[1] != estimator.n_features_in_:
        raise ValueError('El numero de entradas transformadas no coincide con el entrenamiento.')
    return X


class BoostingRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, backend='catboost', loss='absolute_error', n_estimators=200,
                 max_depth=4, learning_rate=0.05, l2_regularization=3.0, random_state=42):
        self.backend = backend
        self.loss = loss
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.l2_regularization = l2_regularization
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True, ensure_all_finite=True)
        if self.loss not in ['absolute_error', 'squared_error']:
            raise ValueError('Perdida no admitida.')
        module = _backend(self.backend)
        self.backend_version_ = module.__version__
        self.n_features_in_ = X.shape[1]
        if self.backend == 'catboost':
            self.estimator_ = module.CatBoostRegressor(
                iterations=self.n_estimators, depth=self.max_depth, learning_rate=self.learning_rate,
                l2_leaf_reg=self.l2_regularization, random_seed=self.random_state,
                loss_function='MAE' if self.loss == 'absolute_error' else 'RMSE',
                thread_count=1, task_type='CPU', allow_writing_files=False, verbose=False)
        else:
            self.estimator_ = module.XGBRegressor(
                n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
                reg_lambda=self.l2_regularization, random_state=self.random_state,
                objective='reg:absoluteerror' if self.loss == 'absolute_error' else 'reg:squarederror',
                n_jobs=1, device='cpu', tree_method='hist', verbosity=0)
        self.estimator_.fit(X, y, sample_weight=sample_weight)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        X = _validar_predictores(self, X)
        return np.asarray(self.estimator_.predict(X), dtype=float).reshape(-1)


class BoostingClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, backend='catboost', n_estimators=200, max_depth=4,
                 learning_rate=0.05, l2_regularization=3.0,
                 class_weight='balanced', random_state=42):
        self.backend = backend
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.l2_regularization = l2_regularization
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, dtype=np.float64, ensure_all_finite=True)
        if self.class_weight not in [None, 'balanced']:
            raise ValueError('class_weight solo admite None o balanced.')
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        encoded = self.encoder_.transform(y)
        if len(self.classes_) < 2:
            raise ValueError('Se requieren al menos dos clases.')
        weights = compute_sample_weight('balanced', encoded) if self.class_weight == 'balanced' else None
        if sample_weight is not None:
            external = np.asarray(sample_weight, dtype=float)
            weights = external if weights is None else weights * external
        module = _backend(self.backend)
        self.backend_version_ = module.__version__
        self.n_features_in_ = X.shape[1]
        multiclass = len(self.classes_) > 2
        if self.backend == 'catboost':
            self.estimator_ = module.CatBoostClassifier(
                iterations=self.n_estimators, depth=self.max_depth, learning_rate=self.learning_rate,
                l2_leaf_reg=self.l2_regularization, random_seed=self.random_state,
                loss_function='MultiClass' if multiclass else 'Logloss',
                thread_count=1, task_type='CPU', allow_writing_files=False, verbose=False)
        else:
            self.estimator_ = module.XGBClassifier(
                n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
                reg_lambda=self.l2_regularization, random_state=self.random_state,
                objective='multi:softprob' if multiclass else 'binary:logistic',
                eval_metric='mlogloss' if multiclass else 'logloss',
                n_jobs=1, device='cpu', tree_method='hist', verbosity=0)
        self.estimator_.fit(X, encoded, sample_weight=weights)
        self.is_fitted_ = True
        return self

    def predict(self, X):
        X = _validar_predictores(self, X)
        encoded = np.asarray(self.estimator_.predict(X)).reshape(-1).astype(int)
        return self.encoder_.inverse_transform(encoded)

    def predict_proba(self, X):
        X = _validar_predictores(self, X)
        native = np.asarray(self.estimator_.predict_proba(X), dtype=float)
        # Ordenar segun los enteros aprendidos por el encoder de ESTE ajuste.
        result = np.zeros((len(X), len(self.classes_)), dtype=float)
        result[:, np.asarray(self.estimator_.classes_, dtype=int)] = native
        return result


def ampliar_candidatos(modelos, quick=False):
    verificar_dependencias()  # Nunca omitir familias silenciosamente.
    regresion, clasificacion = (dict(modelos[0]), dict(modelos[1]))
    spaces = {}
    for backend, title in [('catboost', 'CatBoost'), ('xgboost', 'XGBoost')]:
        for loss, suffix in [('absolute_error', 'MAE'), ('squared_error', 'MSE')]:
            name = title + ' ' + suffix
            regresion[name] = BoostingRegressor(backend=backend, loss=loss,
                n_estimators=20 if quick else 200, max_depth=3 if quick else 4)
            spaces[name] = {'n_estimators': [150, 300], 'max_depth': [3, 5, 7],
                            'learning_rate': [0.03, 0.1], 'l2_regularization': [1.0, 3.0, 10.0]}
        clasificacion[title] = BoostingClassifier(backend=backend,
            n_estimators=20 if quick else 200, max_depth=3 if quick else 4)
        spaces[title] = {'n_estimators': [150, 300], 'max_depth': [3, 5, 7],
                         'learning_rate': [0.03, 0.1], 'l2_regularization': [1.0, 3.0, 10.0],
                         'class_weight': [None, 'balanced']}
    if quick:
        regresion = {k: regresion[k] for k in ['Referencia media', 'Referencia mediana', 'CatBoost MAE', 'XGBoost MAE']}
        clasificacion = {k: clasificacion[k] for k in ['Referencia mayoritaria', 'CatBoost', 'XGBoost']}
    return (regresion, clasificacion), spaces
