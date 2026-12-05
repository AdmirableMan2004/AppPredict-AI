"""Experimentos v3: seleccion por CV, diagnostico historico y CV anidada opcional."""
import argparse
import hashlib
import json
import platform
import sys
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    make_scorer, mean_absolute_error, mean_squared_error, r2_score, log_loss,
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    GridSearchCV, KFold, ParameterSampler, StratifiedKFold, train_test_split,
)
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
CAT = ["Category", "Genres", "Content Rating", "Type"]
NUM = ["Price", "Size_MB", "Min_Android_Ver"]
FEATURES = CAT + NUM
LABELS = ["Baja", "Media", "Alta"]
SEED = 42


def preparar_datos(path=None):
    path = Path(path) if path else ROOT / "dataset" / "googleplaystore.csv"
    raw = pd.read_csv(path)
    required = {"App", "Rating", "Size", "Android Ver", "Installs", *CAT, "Price"}
    if missing := required.difference(raw.columns):
        raise ValueError(f"Columnas ausentes: {sorted(missing)}. Se requiere el CSV ORIGINAL de 2018.")
    df = raw.copy()
    df.index.name = "source_row"
    rating_original = df["Rating"].copy()
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    if (rating_original.notna() & df["Rating"].isna()).any():
        raise ValueError("Rating no numerico; revisar el archivo antes de entrenar.")
    df = df[df["Rating"].isna() | df["Rating"].between(1, 5)].copy()
    after_invalid = len(df)
    if df["App"].isna().any() or df["App"].astype(str).str.strip().eq("").any():
        raise ValueError("Hay aplicaciones sin nombre; no se puede comprobar su identidad.")
    df = df.drop_duplicates("App", keep="first").copy()
    df["Price"] = pd.to_numeric(df["Price"].astype(str).str.replace("$", "", regex=False), errors="coerce")
    if (df["Price"].dropna() < 0).any() or np.isinf(df["Price"].dropna()).any():
        raise ValueError("Precio negativo o infinito.")
    df["Type"] = np.where(df["Price"].isna(), None, np.where(df["Price"] == 0, "Free", "Paid"))
    size = df["Size"].astype(str).str.strip().str.extract(r"^(\d+(?:\.\d+)?)\s*([Mk])$")
    df["Size_MB"] = (pd.to_numeric(size[0], errors="coerce") / np.where(size[1] == "k", 1024, 1)).round(2)
    unknown_size = df["Size"].notna() & df["Size_MB"].isna() & df["Size"].ne("Varies with device")
    if unknown_size.any() or (df["Size_MB"].dropna() <= 0).any():
        raise ValueError("Formato de Size desconocido o tamano no positivo.")
    android = df["Android Ver"].astype(str).str.extract(r"^(\d+\.\d+)")[0]
    df["Min_Android_Ver"] = pd.to_numeric(android, errors="coerce")
    unknown_android = (df["Android Ver"].notna() & df["Min_Android_Ver"].isna()
                       & df["Android Ver"].ne("Varies with device"))
    if unknown_android.any():
        raise ValueError("Formato de Android Ver desconocido.")
    installs = df["Installs"].astype(str).str.replace(r"[+,]", "", regex=True)
    df["Installs"] = pd.to_numeric(installs, errors="coerce")
    if (df["Installs"].isna().any() or not np.isfinite(df["Installs"]).all()
            or (df["Installs"] < 0).any() or (df["Installs"] % 1 != 0).any()):
        raise ValueError("Hay descargas invalidas; revisar dataset antes de crear etiquetas.")
    df["Popularity_Class"] = np.select(
        [df["Installs"] < 10000, df["Installs"] <= 100000],
        ["Baja", "Media"], default="Alta")
    for col in CAT:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
        if df[col].notna().sum() == 0:
            raise ValueError(f"La columna {col} esta completamente vacia.")
    for col in NUM:
        if df[col].notna().sum() == 0:
            raise ValueError(f"La columna {col} esta completamente vacia.")
    df.attrs["auditoria"] = {
        "filas_originales": len(raw), "filas_rating_invalido": len(raw) - after_invalid,
        "duplicados_app_eliminados": after_invalid - len(df), "filas_depuradas": len(df),
        "rating_valido": int(df.Rating.notna().sum()),
        "nulos_predictores": {c: int(df[c].isna().sum()) for c in FEATURES},
        "rangos_observados": {c: {"min": float(df[c].min()), "max": float(df[c].max())} for c in NUM},
        "clases": {k: int(v) for k, v in df.Popularity_Class.value_counts().items()},
        "deduplicacion": "App exacto, primera aparicion; sin identificador de paquete en este CSV",
        "android": "Se conserva la aproximacion numerica v2: 4.0.3 -> 4.0; no es version semantica",
        "size": "Conversion historica v2: k / 1024, redondeo a 2 decimales",
    }
    print(f"Filas originales: {len(raw)} | depuradas: {len(df)} | rating valido: {df.Rating.notna().sum()}", flush=True)
    print("Nulos conservados hasta el pipeline:\n" + df[FEATURES].isna().sum().to_string(), flush=True)
    return df


def pipeline(model, cat_features=None, num_features=None):
    if (cat_features is None) != (num_features is None):
        raise ValueError('Se requieren ambas listas de entradas o ninguna.')
    cat_features = CAT if cat_features is None else list(cat_features)
    num_features = NUM if num_features is None else list(num_features)
    if len(set(cat_features + num_features)) != len(cat_features + num_features):
        raise ValueError('Entradas repetidas o compartidas entre tipos.')
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                          ("scaler", StandardScaler())]), num_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                          ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_features),
    ])
    return Pipeline([("preprocessor", pre), ("model", model)])


def mae_clipped(y, pred):
    return mean_absolute_error(y, np.clip(pred, 1, 5))


def candidatos(quick):
    r = {
        "Referencia media": DummyRegressor(strategy="mean"),
        "Referencia mediana": DummyRegressor(strategy="median"),
        "Ridge": Ridge(alpha=10),
        "Gradient Boosting v2 refit": GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=SEED),
        "Gradient Boosting MAE": GradientBoostingRegressor(loss="absolute_error", n_estimators=150, max_depth=3, random_state=SEED),
        "Gradient Boosting MSE": GradientBoostingRegressor(loss="squared_error", n_estimators=150, max_depth=3, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=4, n_jobs=1, random_state=SEED),
        "Extra Trees": ExtraTreesRegressor(n_estimators=100, max_depth=12, min_samples_leaf=4, n_jobs=1, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, max_leaf_nodes=15, random_state=SEED),
        "HistGradientBoosting MSE": HistGradientBoostingRegressor(loss="squared_error", max_iter=150, max_leaf_nodes=15, random_state=SEED),
    }
    c = {
        "Referencia mayoritaria": DummyClassifier(strategy="most_frequent"),
        "Regresion logistica": LogisticRegression(max_iter=1000, random_state=SEED),
        "Arbol de decision": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=SEED),
        "Gradient Boosting v2 refit": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=3, class_weight="balanced", n_jobs=1, random_state=SEED),
        "Extra Trees": ExtraTreesClassifier(n_estimators=100, max_depth=15, min_samples_leaf=3, class_weight="balanced", n_jobs=1, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, class_weight="balanced", random_state=SEED),
    }
    if quick:
        r = {k: r[k] for k in ["Referencia media", "Referencia mediana", "Ridge"]}
        c = {k: c[k] for k in ["Referencia mayoritaria", "Arbol de decision"]}
    return r, c


def rmse_clipped(y, pred):
    return float(np.sqrt(mean_squared_error(y, np.clip(pred, 1, 5))))


def r2_clipped(y, pred):
    return r2_score(y, np.clip(pred, 1, 5))


def f1_macro_multiclase(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average='macro', zero_division=0)


def f1_weighted_multiclase(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=LABELS, average='weighted', zero_division=0)


def scoring_for(task):
    if task == 'regresion':
        return {'MAE': make_scorer(mae_clipped, greater_is_better=False),
                'RMSE': make_scorer(rmse_clipped, greater_is_better=False),
                'R2': make_scorer(r2_clipped)}
    return {'Accuracy': 'accuracy',
            # Estas funciones no tienen parametro pos_label: el scorer no
            # intenta resolver una clase positiva para una metrica multiclase.
            'F1_Weighted': make_scorer(f1_weighted_multiclase),
            'F1_Macro': make_scorer(f1_macro_multiclase)}


def espacios(name, task):
    if name.startswith('Referencia') or name == 'Gradient Boosting v2 refit':
        return {}
    if name == 'Ridge':
        return {'alpha': [0.1, 1, 10, 100]}
    if name == 'Regresion logistica':
        return {'C': [0.1, 1, 10], 'class_weight': [None, 'balanced']}
    if name == 'Arbol de decision':
        return {'max_depth': [4, 8, 12], 'min_samples_leaf': [3, 8, 20],
                'class_weight': [None, 'balanced']}
    if name in ['Random Forest', 'Extra Trees']:
        space = {'n_estimators': [100, 200], 'max_depth': [8, 12, None],
                 'min_samples_leaf': [2, 5, 12], 'max_features': [0.7, 1.0]}
        if task == 'clasificacion':
            space['class_weight'] = [None, 'balanced']
        return space
    if name in ['Gradient Boosting MAE', 'Gradient Boosting MSE']:
        return {'n_estimators': [100, 200], 'learning_rate': [0.03, 0.1],
                'max_depth': [2, 3], 'min_samples_leaf': [5, 15]}
    if name in ['HistGradientBoosting', 'HistGradientBoosting MSE']:
        space = {'max_iter': [100, 200], 'learning_rate': [0.03, 0.1],
                 'max_leaf_nodes': [7, 15, 31], 'l2_regularization': [0.0, 1.0, 10.0]}
        if task == 'clasificacion':
            space['class_weight'] = [None, 'balanced']
        return space
    raise ValueError(f'No hay espacio definido para {name}')


def grid_candidatos(modelos, task, iterations, extra_spaces=None):
    # Cada familia incluye su configuracion inicial y un presupuesto fijo de variantes.
    grid, names, seen = [], [], set()
    for name, model in modelos.items():
        space = extra_spaces[name] if extra_spaces and name in extra_spaces else espacios(name, task)
        variants = [{}]
        if space and iterations > 1:
            variants.extend(list(ParameterSampler(space, n_iter=iterations - 1, random_state=SEED)))
        for params in variants:
            signature = (name, json.dumps(params, sort_keys=True))
            if signature in seen:
                continue
            seen.add(signature)
            grid.append({'model': [clone(model)], **{'model__' + k: [v] for k, v in params.items()}})
            names.append(name)
    return grid, names


def splitter(task, n):
    cls = KFold if task == 'regresion' else StratifiedKFold
    return cls(n_splits=n, shuffle=True, random_state=SEED)


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'No serializable: {type(value)}')


def guardar_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                               default=json_default, allow_nan=False), encoding='utf-8')


def parametros_elegidos(estimator):
    return {'algoritmo': type(estimator.named_steps['model']).__name__,
            'parametros': estimator.named_steps['model'].get_params(deep=False)}


def buscar(modelos, X, y, task, folds, iterations, jobs, out=None,
           cat_features=None, num_features=None, extra_spaces=None):
    grid, names = grid_candidatos(modelos, task, iterations, extra_spaces)
    primary = 'MAE' if task == 'regresion' else 'F1_Macro'
    cv = list(splitter(task, folds).split(X, y))
    print(f'[{task}] {len(grid)} configuraciones x {folds} particiones; criterio {primary}.', flush=True)
    search = GridSearchCV(pipeline(clone(next(iter(modelos.values()))), cat_features, num_features),
                          grid, scoring=scoring_for(task),
                          refit=primary, cv=cv, n_jobs=jobs, pre_dispatch=jobs,
                          error_score='raise', return_train_score=False)
    with joblib.parallel_config(backend='loky', inner_max_num_threads=1):
        search.fit(X, y)
    result = search.cv_results_
    rows = []
    for i, name in enumerate(names):
        row = {'Modelo': name, 'Configuracion': i,
               'Parametros': json.dumps({k: v for k, v in result['params'][i].items()
                                        if k != 'model'}, default=json_default, sort_keys=True),
               'Fit_segundos_media': float(result['mean_fit_time'][i])}
        for metric in scoring_for(task):
            sign = -1 if metric in ['MAE', 'RMSE'] else 1
            row[metric + '_CV'] = float(sign * result['mean_test_' + metric][i])
            row[metric + '_SD'] = float(result['std_test_' + metric][i])
            for j in range(folds):
                row[f'{metric}_fold_{j+1}'] = float(sign * result[f'split{j}_test_{metric}'][i])
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(primary + '_CV', ascending=task == 'regresion', kind='stable')
    if out:
        table.to_csv(out / f'busqueda_{task}.csv', index=False)
        table.drop_duplicates('Modelo').to_csv(out / f'comparacion_{task}.csv', index=False)
        guardar_json(out / f'folds_{task}.json', [
            {'fold': j + 1, 'entrenamiento': X.index[a].tolist(), 'validacion': X.index[b].tolist()}
            for j, (a, b) in enumerate(cv)])
    print(table.drop_duplicates('Modelo')[['Modelo', primary + '_CV']].to_string(index=False), flush=True)
    return search.best_estimator_, names[search.best_index_], table


def particiones(df):
    r = df.dropna(subset=['Rating'])
    result = {}
    for task, data, target in [('regresion', r, 'Rating'), ('clasificacion', df, 'Popularity_Class')]:
        train_ids, historical_ids = train_test_split(
            data.index.to_numpy(), test_size=.2, random_state=SEED,
            stratify=data[target] if task == 'clasificacion' else None)
        result[task] = (data.loc[train_ids, FEATURES], data.loc[historical_ids, FEATURES],
                        data.loc[train_ids, target], data.loc[historical_ids, target])
    return result


def evaluar_reg(model, X, y):
    pred = model.predict(X)
    return {'MAE': float(mae_clipped(y, pred)), 'RMSE': float(rmse_clipped(y, pred)),
            'R2': float(r2_clipped(y, pred))}


def evaluar_clf(model, X, y):
    pred = model.predict(X)
    metrics = {'Accuracy': float(accuracy_score(y, pred)),
               'F1_Weighted': float(f1_score(y, pred, labels=LABELS, average='weighted', zero_division=0)),
               'F1_Macro': float(f1_score(y, pred, labels=LABELS, average='macro', zero_division=0))}
    if hasattr(model, 'predict_proba'):
        metrics['LogLoss'] = float(log_loss(y, model.predict_proba(X), labels=model.classes_))
    return metrics


def exportar_predicciones(model, X, y, task, out, prefix):
    preds = model.predict(X)
    result = pd.DataFrame({'source_row': X.index, 'real': y.to_numpy(),
                           'predicha': np.clip(preds, 1, 5) if task == 'regresion' else preds})
    if task == 'clasificacion':
        matrix = pd.DataFrame(confusion_matrix(y, preds, labels=LABELS), index=LABELS, columns=LABELS)
        matrix.to_csv(out / f'{prefix}_matriz_confusion.csv', index_label='Real / Predicha')
        pd.DataFrame(classification_report(y, preds, labels=LABELS, target_names=LABELS,
                                          output_dict=True, zero_division=0)).T.to_csv(
                                              out / f'{prefix}_reporte_clasificacion.csv')
        if hasattr(model, 'predict_proba'):
            for label, prob in zip(model.classes_, model.predict_proba(X).T):
                result['prob_' + label] = prob
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(matrix.to_numpy(), display_labels=LABELS).plot(ax=ax, cmap='Blues', colorbar=False)
        ax.set_title('Diagnostico historico; no prueba independiente')
        fig.tight_layout()
        fig.savefig(out / f'{prefix}_matriz_confusion.png', dpi=160)
        plt.close(fig)
    result.to_csv(out / f'{prefix}_predicciones_{task}.csv', index=False)


def evaluacion_anidada(modelos, X, y, task, folds, iterations, jobs, out,
                      cat_features=None, num_features=None, extra_spaces=None):
    # Cada particion externa repite TODA la seleccion, sin conocer sus objetivos de validacion.
    rows, predictions, split_manifest = [], [], []
    for j, (a, b) in enumerate(splitter(task, folds).split(X, y), 1):
        print(f'CV anidada [{task}] externa {j}/{folds}', flush=True)
        nested_dir = out / f'nested_{task}_{j}'
        nested_dir.mkdir()
        best, name, _ = buscar(modelos, X.iloc[a], y.iloc[a], task, folds,
                              iterations, jobs, nested_dir, cat_features, num_features, extra_spaces)
        metric = evaluar_reg if task == 'regresion' else evaluar_clf
        rows.append({'fold': j, 'Modelo': name, **metric(best, X.iloc[b], y.iloc[b])})
        pred = best.predict(X.iloc[b])
        predictions.append(pd.DataFrame({X.index.name or 'source_row': X.index[b], 'fold': j,
                                        'real': y.iloc[b].to_numpy(),
                                        'predicha': np.clip(pred, 1, 5) if task == 'regresion' else pred}))
        split_manifest.append({'fold': j, 'train': X.index[a].tolist(), 'validacion': X.index[b].tolist()})
        pd.DataFrame(rows).to_csv(out / f'anidada_{task}_folds.csv', index=False)
    guardar_json(out / f'anidada_{task}_particiones.json', split_manifest)
    pd.concat(predictions).to_csv(out / f'anidada_{task}_predicciones.csv', index=False)
    values = pd.DataFrame(rows).drop(columns=['fold', 'Modelo'])
    summary = {'tipo': 'Validacion interna anidada en el 80%; no validacion externa ni temporal',
               'folds_externos': folds, 'folds_internos': folds,
               'metricas': {col: {'media': float(values[col].mean()),
                                  'sd': float(values[col].std(ddof=0))} for col in values}}
    guardar_json(out / f'anidada_{task}_resumen.json', summary)
    return summary


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='Prueba tecnica reducida de 2 folds, sin resultados finales.')
    parser.add_argument('--check-only', action='store_true', help='Audita el dataset y las particiones sin entrenar.')
    parser.add_argument('--nested', action='store_true', help='CV anidada de 5 x 5; repite toda la busqueda por fold externo.')
    parser.add_argument('--task', choices=['ambas', 'regresion', 'clasificacion'], default='ambas',
                        help='Tarea a ejecutar. Permite ampliar regresion sin repetir clasificacion.')
    parser.add_argument('--jobs', type=int, choices=[1, 2], default=2, help='Procesos CV (1 o 2 para limitar memoria).')
    parser.add_argument('--search-iterations', type=int, default=3, help='Configuraciones por familia: inicial + variantes; de 1 a 20.')
    parser.add_argument('--data', type=Path, default=ROOT / 'dataset' / 'googleplaystore.csv')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'experiments' / 'v3')
    args = parser.parse_args()
    if not 1 <= args.search_iterations <= 20:
        parser.error('--search-iterations debe estar entre 1 y 20')
    if args.quick and args.nested:
        parser.error('--quick y --nested son excluyentes; la CV anidada se reserva para el protocolo completo')
    if not args.data.is_file():
        parser.error(f'No existe {args.data}; copia entrenar_v3.py a la raiz del proyecto')
    # El destino nunca puede invadir modelos activos ni otros directorios del proyecto.
    if args.output_root.resolve() != (ROOT / 'experiments' / 'v3').resolve():
        protected = [ROOT / 'models', ROOT / 'app', ROOT / 'dataset', ROOT / 'notebooks']
        if any(args.output_root.resolve().is_relative_to(p.resolve()) for p in protected):
            parser.error('El destino no puede estar en models/, app/, dataset/ o notebooks/')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    mode = 'check' if args.check_only else ('quick' if args.quick else 'completo')
    out = args.output_root / f'{mode}_{stamp}_{uuid4().hex[:8]}'
    out.mkdir(parents=True, exist_ok=False)
    versions = {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                'pandas': pd.__version__, 'numpy': np.__version__, 'joblib': joblib.__version__}
    manifest = {'estado': 'en_proceso', 'modo': mode, 'versiones': versions,
                'dataset': str(args.data.resolve()), 'dataset_sha256': hash_file(args.data),
                'script_sha256': hash_file(Path(__file__)), 'semilla': SEED,
                'argumentos': vars(args), 'salida': str(out.resolve()),
                'advertencia': 'El holdout historico ya se utilizo en v2. No es prueba independiente.'}
    guardar_json(out / 'ejecucion.json', manifest)
    original_files = [p for p in (ROOT / 'models').glob('*') if p.is_file()]
    original_hashes = {str(p): hash_file(p) for p in original_files}
    t0 = perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter('always')
            df = preparar_datos(args.data)
            guardar_json(out / 'auditoria_datos.json', df.attrs['auditoria'])
            splits = particiones(df)
            if args.task != 'ambas':
                splits = {args.task: splits[args.task]}
            manifest['features'] = FEATURES
            manifest['etiquetas'] = LABELS
            manifest['umbrales'] = {'Baja': 'Installs < 10000', 'Media': '10000 <= Installs <= 100000',
                                    'Alta': 'Installs > 100000'}
            manifest['particiones'] = {}
            for task, (Xtr, Xhist, ytr, yhist) in splits.items():
                manifest['particiones'][task] = {'train': Xtr.index.tolist(), 'historico': Xhist.index.tolist()}
                if set(Xtr.index) & set(Xhist.index):
                    raise AssertionError('Particiones solapadas')
                if set(df.loc[Xtr.index, 'App']) & set(df.loc[Xhist.index, 'App']):
                    raise AssertionError('Aplicaciones repetidas entre particiones')
            guardar_json(out / 'ejecucion.json', manifest)
            if not args.check_only:
                folds = 2 if args.quick else 5
                iterations = 1 if args.quick else args.search_iterations
                models_r, models_c = candidatos(args.quick)
                metrics = {'modo': mode, 'folds_seleccion': folds,
                           'CV_seleccion': 'Se usa para elegir; su mejor puntuacion puede ser optimista.',
                           'historico': '20% conocido en v2; solo diagnostico, no prueba independiente.',
                           'probabilidades': 'predict_proba sin calibracion; no porcentaje de exito ni exactitud individual.',
                           'anidada': {}}
                for task, models in [('regresion', models_r), ('clasificacion', models_c)]:
                    if task not in splits:
                        continue
                    Xtr, Xhist, ytr, yhist = splits[task]
                    if args.nested:
                        metrics['anidada'][task] = evaluacion_anidada(
                            models, Xtr, ytr, task, folds, iterations, args.jobs, out)
                    best, name, table = buscar(models, Xtr, ytr, task, folds, iterations, args.jobs, out)
                    metric = evaluar_reg if task == 'regresion' else evaluar_clf
                    metrics[task] = {'modelo': name, **parametros_elegidos(best),
                                     'diagnostico_historico': metric(best, Xhist, yhist)}
                    exportar_predicciones(best, Xhist, yhist, task, out, 'historico')
                    # Referencias del MISMO split y pipeline; no se cargan joblib v2 entrenados con otros datos.
                    base_rows = []
                    for base_name, model in models.items():
                        if base_name.startswith('Referencia') or base_name == 'Gradient Boosting v2 refit':
                            baseline = pipeline(clone(model)).fit(Xtr, ytr)
                            base_rows.append({'Modelo': base_name, **metric(baseline, Xhist, yhist)})
                    pd.DataFrame(base_rows).to_csv(out / f'historico_referencias_{task}.csv', index=False)
                    if not args.quick:
                        # Importancia DESCRIPTIVA en holdout conocido, nunca para elegir entradas/modelos.
                        primary = 'MAE' if task == 'regresion' else 'F1_Macro'
                        importance = permutation_importance(best, Xhist, yhist,
                            scoring=scoring_for(task)[primary], n_repeats=5, random_state=SEED, n_jobs=1)
                        pd.DataFrame({'Variable': FEATURES, 'Importancia_media': importance.importances_mean,
                                      'Importancia_SD': importance.importances_std}).sort_values(
                                          'Importancia_media', ascending=False).to_csv(
                                              out / f'historico_importancia_{task}.csv', index=False)
                    # Solo el ganador por CV; el modelo activo sigue siendo v2. Se entrena en el 80%.
                    filename = 'candidato_rating.joblib' if task == 'regresion' else 'candidato_popularidad.joblib'
                    joblib.dump(best, out / filename, compress=3)
                    loaded = joblib.load(out / filename)
                    np.testing.assert_array_equal(best.predict(Xhist.iloc[:3]), loaded.predict(Xhist.iloc[:3]))
                    guardar_json(out / 'metricas.json', metrics)
                print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
            (out / 'advertencias.txt').write_text('\n'.join(str(w.message) for w in caught), encoding='utf-8')
        if original_hashes != {str(p): hash_file(p) for p in original_files}:
            raise AssertionError('Cambio inesperado en los artefactos originales')
        manifest['estado'] = 'completado'
        manifest['modelos_originales_sha256'] = original_hashes
    except Exception:
        manifest['estado'] = 'fallido'
        (out / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    finally:
        manifest['duracion_segundos'] = perf_counter() - t0
        guardar_json(out / 'ejecucion.json', manifest)
        print(f'Archivos de esta ejecucion: {out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
