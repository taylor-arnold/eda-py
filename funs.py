import polars as pl
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm
from scipy.stats import chi2_contingency
from scipy.sparse import csr_matrix
import numpy as np

from typing import Union, Sequence, Optional, List, Any

import polars as pl
from io import StringIO
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay

from patsy import dmatrices, ModelDesc

ExprLike = Union[str, pl.Expr]
ExprListLike = Union[ExprLike, Sequence[ExprLike]]


################################################################################
# exports

def fit_statsmodels(df, kind: str, formula: str, raw: bool = False, **kwargs):

    MODEL_MAP = {
        # custom methods
        "ttest1": None,
        "ttest2": None,
        "anova": None,
        "chi2": None, 
        "gtest": None, 

        # core formula API
        "ols": smf.ols,
        "wls": smf.wls,
        "gls": smf.gls,
        "glsar": smf.glsar,
        "rlm": smf.rlm,
        "glm": smf.glm,
        "glmgam": smf.glmgam,
        "logit": smf.logit,
        "probit": smf.probit,
        "mnlogit": smf.mnlogit,
        "poisson": smf.poisson,
        "negativebinomial": smf.negativebinomial,
        "quantreg": smf.quantreg,
        "mixedlm": smf.mixedlm,

        # GEE variants
        "gee": smf.gee,
        "nominal_gee": smf.nominal_gee,
        "ordinal_gee": smf.ordinal_gee,

        # duration / survival
        "phreg": smf.phreg,  

        # conditional models (not in formula API; mapped to regular classes)
        "conditional_logit": smf.logit,
        "conditional_mnlogit": smf.mnlogit,
        "conditional_poisson": smf.poisson,
    }

    if kind not in MODEL_MAP:
        raise ValueError(f"Unsupported model type: {kind!r}")

    pdf = df.to_pandas()

    if kind == "ttest1":
        return _one_sample_ttest(pdf, formula)
    elif kind == "ttest2":
        return _two_sample_ttest(pdf, formula)
    elif kind == "anova":
        return _oneway_anova(pdf, formula)
    elif kind == "chi2":
        return _chi2_test(pdf, formula)
    elif kind == "gtest":
        return _g_test(pdf, formula)

    model_ctor = MODEL_MAP[kind]
    model = model_ctor(formula=formula, data=pdf, **kwargs).fit(disp=False)

    if raw:
        return model
    else:
        return _simple_table_to_polars(model.summary().tables[1])


def to_dtm(
    df: pl.DataFrame,
    doc_col: ExprLike,
    term_col: ExprLike,
    weight_col: ExprLike | None = None,
    target_col: ExprLike | None = None,
    top_n_terms: int | None = None,
):

    def _to_expr(x: ExprLike) -> pl.Expr:
        if isinstance(x, pl.Expr):
            return x
        return pl.col(x)

    doc_expr = _to_expr(doc_col)
    term_expr = _to_expr(term_col)

    if weight_col is None:
        df_agg = df.group_by([doc_expr, term_expr]).agg(
            pl.len().alias("__weight__")
        )
    else:
        weight_expr = _to_expr(weight_col)
        df_agg = df.group_by([doc_expr, term_expr]).agg(
            weight_expr.sum().alias("__weight__")
        )

    if df_agg.height == 0:
        empty_mat = csr_matrix((0, 0))
        empty_docs = np.array([], dtype=object)
        empty_terms = np.array([], dtype=object)
        y = None
        if target_col is not None:
            y = np.array([])
        return empty_mat, empty_docs, empty_terms, y

    if top_n_terms is not None:
        term_totals = (
            df_agg.group_by(term_expr)
            .agg(pl.col("__weight__").sum().alias("__weight__"))
            .sort("__weight__", descending=True)
        )
        top_terms = (
            term_totals.select(term_expr)
            .head(top_n_terms)
            .to_series()
            .to_list()
        )
        df_agg = df_agg.filter(term_expr.is_in(top_terms))

        if df_agg.height == 0:
            empty_mat = csr_matrix((0, 0))
            empty_docs = np.array([], dtype=object)
            empty_terms = np.array([], dtype=object)
            y = None
            if target_col is not None:
                y = np.array([])
            return empty_mat, empty_docs, empty_terms, y

    doc_index = (
        df_agg.select(doc_expr.unique().sort())
        .to_series()
        .to_list()
    )
    term_index = (
        df_agg.select(term_expr.unique().sort())
        .to_series()
        .to_list()
    )

    doc_to_row = {doc: i for i, doc in enumerate(doc_index)}
    term_to_col = {term: j for j, term in enumerate(term_index)}

    doc_vals = df_agg.select(doc_expr).to_series().to_list()
    term_vals = df_agg.select(term_expr).to_series().to_list()
    row_ids = np.fromiter((doc_to_row[d] for d in doc_vals), dtype=int)
    col_ids = np.fromiter((term_to_col[t] for t in term_vals), dtype=int)
    data = df_agg["__weight__"].to_numpy()

    mat = csr_matrix(
        (data, (row_ids, col_ids)), shape=(len(doc_index), len(term_index))
    )

    y = None
    if target_col is not None:
        tgt_expr = _to_expr(target_col)
        dt = (
            df.select([doc_expr.alias("__doc__"), tgt_expr.alias("__target__")])
            .unique(subset=["__doc__"])
        )
        docs_y = dt.select(pl.col("__doc__")).to_series().to_list()
        targets_y = dt.select(pl.col("__target__")).to_series().to_list()
        doc_to_target = dict(zip(docs_y, targets_y))
        y = np.array([doc_to_target.get(d, np.nan) for d in doc_index])

    return mat, np.array(doc_index, dtype=object), np.array(term_index, dtype=object), y


################################################################################
# helper functions

def _parse_formula_vars(formula: str):
    """Extract LHS and RHS variable names from a formula using patsy."""
    desc = ModelDesc.from_formula(formula)

    # Extract LHS variable(s)
    lhs_vars = []
    for term in desc.lhs_termlist:
        for factor in term.factors:
            lhs_vars.append(factor.code)

    # Extract RHS variable(s), excluding intercept
    rhs_vars = []
    for term in desc.rhs_termlist:
        for factor in term.factors:
            rhs_vars.append(factor.code)

    return lhs_vars, rhs_vars


def _simple_table_to_polars(tbl):
    csv_str = tbl.as_csv()

    cleaned = "\n".join(
        ",".join(field.strip() for field in line.split(","))
        for line in csv_str.splitlines()
    )
    df = pl.read_csv(StringIO(cleaned))

    return df


def _one_sample_ttest(df, formula: str) -> pl.DataFrame:

    # Extract response variable via patsy
    y, _ = dmatrices(formula, data=df, return_type="dataframe")
    y = y.iloc[:, 0]  # take the single response column as a Series

    # Use DescrStatsW for one-sample t-test (H0: mean = 0)
    descr = sm.stats.DescrStatsW(y)
    t_stat, p_value, df_val = descr.ttest_mean(value=0.0)

    # Confidence interval (95% CI) for the mean
    ci_low, ci_high = descr.tconfint_mean(alpha=0.05)

    out = pl.DataFrame(
        {
            "mean":        [y.mean()],
            "t":           [float(t_stat)],
            "P>|t|":       [float(p_value)],
            "[0.025":      [float(ci_low)],
            "0.975]":      [float(ci_high)],
        }
    )

    return out


def _two_sample_ttest(df, formula: str) -> pl.DataFrame:

    model = smf.ols(formula=formula, data=df)
    result = model.fit()

    param_index = list(result.params.index)
    intercept_names = {"intercept", "const"}
    non_intercepts = [
        name for name in param_index
        if name.lower() not in intercept_names
    ]

    if len(non_intercepts) != 1:
        raise ValueError(
            f"Expected exactly one non-intercept parameter (binary factor), "
            f"found {len(non_intercepts)}: {non_intercepts}"
        )

    term = non_intercepts[0]

    import re
    match = re.match(r"(?:C\()?(\w+)\)?(?:\[T\.(.+)\])?", term)
    if match:
        group_var = match.group(1)
        comparison_level = match.group(2)
    else:
        group_var = term
        comparison_level = None

    # Get unique levels and compute means
    levels = sorted(df[group_var].unique())
    if len(levels) != 2:
        raise ValueError(f"Expected exactly 2 levels, found {len(levels)}: {levels}")

    # Reference level is alphabetically first (intercept), comparison is second
    level1 = levels[0]  # reference level
    level2 = levels[1]  # comparison level

    # Get response variable (left side of formula)
    lhs_vars, _ = _parse_formula_vars(formula)
    response_var = lhs_vars[0]

    mean1 = float(df[df[group_var] == level1][response_var].mean())
    mean2 = float(df[df[group_var] == level2][response_var].mean())

    # Extract coefficient stats for that term
    estimate = float(result.params[term])          # difference in means (level2 - level1)
    statistic = float(result.tvalues[term])        # t-statistic
    p_value = float(result.pvalues[term])          # p-value

    ci = result.conf_int(alpha=0.05)               # 95% CI
    ci_lower = float(ci.loc[term, 0])
    ci_upper = float(ci.loc[term, 1])

    return pl.DataFrame(
        {
            "level1": [level1],
            "level2": [level2],
            "mean1": [mean1],
            "mean2": [mean2],
            "mean_diff": [estimate],
            "t": [statistic],
            "P>|t|": [p_value],
            "[0.025": [ci_lower],
            "0.975]": [ci_upper],
        }
    )


def _oneway_anova(df: pl.DataFrame, formula: str) -> pl.DataFrame:
    model = smf.ols(formula=formula, data=df)
    result = model.fit()

    anova_tbl = anova_lm(result, typ=2)
    anova_tbl = anova_tbl.reset_index()
    return pl.DataFrame(anova_tbl)


def _chi2_test(df, formula: str) -> pl.DataFrame:
    # Parse formula: "row_var ~ col_var"
    lhs_vars, rhs_vars = _parse_formula_vars(formula)
    row_var = lhs_vars[0]
    col_var = rhs_vars[0]

    # Create contingency table
    contingency = df.groupby([row_var, col_var]).size().unstack(fill_value=0)

    # Run chi-squared test for independence
    chi2, p_value, dof, expected = chi2_contingency(contingency)

    return pl.DataFrame(
        {
            "χ²":     [float(chi2)],
            "df":     [int(dof)],
            "P>|χ²|": [float(p_value)]
        }
    )


def _g_test(df, formula: str) -> pl.DataFrame:
    # Parse formula: "row_var ~ col_var"
    lhs_vars, rhs_vars = _parse_formula_vars(formula)
    row_var = lhs_vars[0]
    col_var = rhs_vars[0]

    # Create contingency table
    contingency = df.groupby([row_var, col_var]).size().unstack(fill_value=0)

    # Run chi-squared test for independence
    g_stat, p_value, dof, expected = chi2_contingency(contingency, lambda_="log-likelihood")

    return pl.DataFrame(
        {
            "G":      [float(g_stat)],
            "df":     [int(dof)],
            "P>|G|":  [float(p_value)],
        }
    )


############################

import polars as pl
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, ElasticNet, ElasticNetCV, LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN
import umap

from sklearn.metrics import ConfusionMatrixDisplay


SUPPORTED_MODELS = {
    "linear_regression": LinearRegression,
    "elastic_net": ElasticNet,
    "elastic_net_cv": ElasticNetCV,
    "logistic_regression": LogisticRegression,
    "logistic_regression_cv": LogisticRegressionCV,
    "gradient_boosting_classifier": GradientBoostingClassifier,
    "gradient_boosting_regressor": GradientBoostingRegressor,
    "random_forest_classifier": RandomForestClassifier,
    "random_forest_regressor": RandomForestRegressor,
}

DIMRED_MODELS = {
    "pca": PCA,
    "tsne": TSNE,
    "umap": umap.UMAP,
}

CLUSTER_MODELS = {
    "kmeans": KMeans,
    "dbscan": DBSCAN,
}

class SkWrapperClass:
    def __init__(self, model_name, model, df, X, y, index, train_idx, test_idx, X_train, X_test, y_train, y_test, column_names):
        self.model_name = model_name
        self.model = model
        self.df = df
        self.X = X
        self.y = y
        self.index = index
        self.train_idx = train_idx
        self.test_idx = test_idx
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.column_names = column_names

    def predict(self, full=False):
        predictions = self.model.predict(self.X)
        index_labels = np.empty(len(self.X), dtype=object)
        index_labels[self.train_idx] = "train"
        index_labels[self.test_idx] = "test"
        result = pl.DataFrame({
            "index_": index_labels.tolist(),
            "target_": self.y.tolist(),
            "prediction_": predictions.tolist()
        })
        if full:
            return pl.concat([self.df, result], how="horizontal")
        return result

    def predict_proba(self, full=False):
        if self.model_name not in ["logistic_regression", "logistic_regression_cv", "gradient_boosting_classifier", "random_forest_classifier"]:
            raise ValueError(f"Model '{self.model_name}' is not a classifier. Use logistic_regression, logistic_regression_cv, gradient_boosting_classifier, or random_forest_classifier.")
        predictions = self.model.predict(self.X)
        probabilities = self.model.predict_proba(self.X)
        max_probabilities = probabilities.max(axis=1)
        index_labels = np.empty(len(self.X), dtype=object)
        index_labels[self.train_idx] = "train"
        index_labels[self.test_idx] = "test"
        classes = self.model.named_steps["model"].classes_
        data = {
            "index_": index_labels.tolist(),
            "target_": self.y.tolist(),
            "prediction_": predictions.tolist(),
            "prob_pred_": max_probabilities.tolist()
        }
        for i, cls in enumerate(classes):
            data[str(cls)] = probabilities[:, i].tolist()
        result = pl.DataFrame(data)
        if full:
            return pl.concat([self.df, result], how="horizontal")
        return result

    def coef(self, raw=False):
        if self.model_name not in ["linear_regression", "elastic_net", "elastic_net_cv", "logistic_regression", "logistic_regression_cv"]:
            raise ValueError(f"Model '{self.model_name}' does not have coefficients. Use linear_regression, elastic_net, elastic_net_cv, logistic_regression, or logistic_regression_cv.")
        fitted_model = self.model.named_steps["model"]
        scaler = self.model.named_steps["scaler"]

        if raw:
            scaled_coef = fitted_model.coef_
            coef = scaled_coef / scaler.scale_
            intercept = fitted_model.intercept_ - np.dot(coef, scaler.mean_)
        else:
            coef = fitted_model.coef_
            intercept = fitted_model.intercept_

        # Handle multi-class case where coef_ is 2D (n_classes, n_features)
        if coef.ndim == 2:
            classes = fitted_model.classes_
            data = {"name": list(self.column_names)}
            for i, cls in enumerate(classes):
                data[str(cls)] = list(coef[i])
            df = pl.DataFrame(data)

            intercept_data = {"name": ["Intercept"]}
            for i, cls in enumerate(classes):
                intercept_data[str(cls)] = [intercept[i]]
            intercept_row = pl.DataFrame(intercept_data)
            return pl.concat([intercept_row, df])
        else:
            # Binary classification or regression (1D coef)
            df = pl.DataFrame({
                "name": list(self.column_names),
                "param": list(coef)
            }).sort("param", descending=True)

            intercept_row = pl.DataFrame({
                "name": ["Intercept"],
                "param": [intercept]
            })
            return pl.concat([intercept_row, df])

    def importance(self):
        if self.model_name not in ["gradient_boosting_classifier", "gradient_boosting_regressor", "random_forest_classifier", "random_forest_regressor"]:
            raise ValueError(f"Model '{self.model_name}' does not have feature importances. Use gradient_boosting_classifier, gradient_boosting_regressor, random_forest_classifier, or random_forest_regressor.")
        fitted_model = self.model.named_steps["model"]
        return pl.DataFrame({
            "name": list(self.column_names),
            "importance": fitted_model.feature_importances_.tolist()
        })

    def alpha(self):
        if self.model_name not in ["elastic_net_cv", "logistic_regression_cv"]:
            raise ValueError(f"Model '{self.model_name}' does not have a CV-selected alpha. Use elastic_net_cv or logistic_regression_cv.")
        fitted_model = self.model.named_steps["model"]
        if self.model_name == "elastic_net_cv":
            return fitted_model.alpha_
        else:
            return fitted_model.C_

    def score(self):
        regression_models = ["linear_regression", "elastic_net", "elastic_net_cv", "gradient_boosting_regressor", "random_forest_regressor"]
        if self.model_name in regression_models:
            y_train_pred = self.model.predict(self.X_train)
            y_test_pred = self.model.predict(self.X_test)
            train_rmse = np.sqrt(np.mean((self.y[self.train_idx] - y_train_pred) ** 2))
            test_rmse = np.sqrt(np.mean((self.y[self.test_idx] - y_test_pred) ** 2))
            return {"train": train_rmse, "test": test_rmse}
        else:
            return {
                "train": self.model.score(self.X_train, self.y[self.train_idx]),
                "test": self.model.score(self.X_test, self.y[self.test_idx])
            }

    def confusion_matrix(self, kind="test"):
        if self.model_name not in ["logistic_regression", "logistic_regression_cv", "gradient_boosting_classifier", "random_forest_classifier"]:
            raise ValueError(f"Model '{self.model_name}' is not a classifier. Use logistic_regression, logistic_regression_cv, gradient_boosting_classifier, or random_forest_classifier.")
        if kind == "test":
            y_true = self.y[self.test_idx]
            y_pred = self.model.predict(self.X_test)
        elif kind == "train":
            y_true = self.y[self.train_idx]
            y_pred = self.model.predict(self.X_train)
        elif kind == "all":
            y_true = self.y
            y_pred = self.model.predict(self.X)
        else:
            raise ValueError(f"kind must be 'test', 'train', or 'all', got '{kind}'")
        return ConfusionMatrixDisplay.from_predictions(y_true, y_pred, xticks_rotation="vertical")


class SkWrapperDimred:
    def __init__(self, model_name, model, df, X, column_names, embedding):
        self.model_name = model_name
        self.model = model
        self.df = df
        self.X = X
        self.column_names = column_names
        self.embedding = embedding

    def predict(self, prefix="dr", array=False, full=False):
        data = {}
        if array:
            data[prefix] = self.embedding.tolist()
            result = pl.DataFrame(data).cast({prefix: pl.Array(pl.Float64, self.embedding.shape[1])})
        else:
            n_components = self.embedding.shape[1]
            pad_width = len(str(n_components - 1))
            for i in range(n_components):
                col_name = f"{prefix}{str(i).zfill(pad_width)}"
                data[col_name] = self.embedding[:, i].tolist()
            result = pl.DataFrame(data)

        if full:
            return pl.concat([self.df, result], how="horizontal")
        return result


class SkWrapperCluster:
    def __init__(self, model_name, model, df, X, column_names, labels):
        self.model_name = model_name
        self.model = model
        self.df = df
        self.X = X
        self.column_names = column_names
        self.labels = labels

    def predict(self, full=False):
        labels = self.labels
        n_samples = len(labels)
        distances = np.zeros(n_samples)

        if self.model_name == "kmeans":
            # transform gives distances to all cluster centers
            all_distances = self.model.transform(self.X)
            for i in range(n_samples):
                distances[i] = all_distances[i, labels[i]]
        elif self.model_name == "dbscan":
            # compute centroids for each cluster (excluding noise points labeled -1)
            unique_labels = set(labels) - {-1}
            centroids = {}
            for label in unique_labels:
                mask = labels == label
                centroids[label] = self.X[mask].mean(axis=0)

            for i in range(n_samples):
                if labels[i] == -1:
                    # noise point: distance is NaN
                    distances[i] = np.nan
                else:
                    distances[i] = np.linalg.norm(self.X[i] - centroids[labels[i]])

        result = pl.DataFrame({
            "label_": labels.tolist(),
            "dist_": distances.tolist()
        })

        if full:
            return pl.concat([self.df, result], how="horizontal")
        return result


def fit_sklearn(df, model_name, target=None, features=None, drop=None, test_size=0.3, random_state=0, stratify=None, **kwargs):
    all_models = {**SUPPORTED_MODELS, **DIMRED_MODELS, **CLUSTER_MODELS}
    if model_name not in all_models:
        raise ValueError(f"Model '{model_name}' not supported. Choose from: {list(all_models.keys())}")

    # Determine model type
    is_supervised = model_name in SUPPORTED_MODELS
    is_dimred = model_name in DIMRED_MODELS
    is_cluster = model_name in CLUSTER_MODELS

    # Handle target variable
    target_name = None
    y = None
    if target is not None:
        if is_dimred or is_cluster:
            raise ValueError("Dimensionality reduction and clustering models do not use a target variable.")
        target_name = df.select(target).columns[0]
        y = df.select(target).to_numpy().ravel()
    elif is_supervised:
        raise ValueError("Supervised models require a target variable.")

    # Select features
    if features is not None:
        X_df = df.select(features)
    elif drop is not None:
        drop_names = df.select(drop).columns
        exclude = set(drop_names)
        if target_name is not None:
            exclude.add(target_name)
        all_columns = [col for col in df.columns if col not in exclude]
        X_df = df.select(all_columns)
    else:
        if target_name is not None:
            all_columns = [col for col in df.columns if col != target_name]
        else:
            all_columns = df.columns
        X_df = df.select(all_columns)

    # Check if single column with List/Array type - expand to matrix
    if len(X_df.columns) == 1:
        col_dtype = X_df.dtypes[0]
        if isinstance(col_dtype, (pl.List, pl.Array)):
            X = np.vstack(X_df.to_series().to_list())
            n_cols = X.shape[1]
            pad_width = len(str(n_cols - 1))
            column_names = [f"col{str(i).zfill(pad_width)}" for i in range(n_cols)]
        else:
            column_names = X_df.columns
            X = X_df.to_numpy()
    else:
        column_names = X_df.columns
        X = X_df.to_numpy()

    # Supervised models: train/test split
    if is_supervised:
        index = np.arange(len(df))

        stratify_array = None
        if stratify is not None:
            stratify_array = df.select(stratify).to_numpy().ravel()

        train_idx, test_idx = train_test_split(
            index,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_array
        )

        X_train = X[train_idx]
        X_test = X[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        model_class = SUPPORTED_MODELS[model_name]
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model_class(**kwargs))
        ])

        pipeline.fit(X_train, y_train)

        return SkWrapperClass(
            model_name=model_name,
            model=pipeline,
            df=df,
            X=X,
            y=y,
            index=index,
            train_idx=train_idx,
            test_idx=test_idx,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            column_names=column_names
        )

    # Dimensionality reduction models
    elif is_dimred:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model_class = DIMRED_MODELS[model_name]
        model = model_class(**kwargs)
        embedding = model.fit_transform(X_scaled)

        return SkWrapperDimred(
            model_name=model_name,
            model=model,
            df=df,
            X=X_scaled,
            column_names=column_names,
            embedding=embedding
        )

    # Clustering models
    elif is_cluster:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model_class = CLUSTER_MODELS[model_name]
        model = model_class(**kwargs)
        model.fit(X_scaled)
        labels = model.labels_

        return SkWrapperCluster(
            model_name=model_name,
            model=model,
            df=df,
            X=X_scaled,
            column_names=column_names,
            labels=labels
        )


import math
import numpy as np
import matplotlib.pyplot as plt
import polars as pl


def plot_mnist_grid(mnist):
    mnist = mnist.head(100)

    pixel_cols = [f"p{i:03d}" for i in range(1, 28 * 28 + 1)]

    labels = mnist.select("label").to_numpy().reshape(-1)
    pixels = mnist.select(pixel_cols).to_numpy()

    n = mnist.height
    n_cols = 10
    n_rows = math.ceil(n / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.5, n_rows * 1.5), squeeze=False)

    for i in range(n_rows * n_cols):
        ax = axes[i // n_cols][i % n_cols]
        ax.axis("off")

        if i < n:
            img = pixels[i].reshape(28, 28)
            ax.imshow(img, cmap="gray", interpolation="nearest")
            ax.set_title(str(int(labels[i])), fontsize=10)

    plt.tight_layout()
    plt.show()


def plot_image_grid(df, ncol=10, label_name="label", filepath="filepath", limit=100):
    import math
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image

    df = df.head(limit)
    n = df.height
    if n == 0:
        return

    nrow = math.ceil(n / ncol)

    paths = df.select(filepath).to_series().to_list()
    labels = None
    if label_name is not None and label_name in df.columns:
        labels = df.select(label_name).to_series().to_list()

    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2, nrow * 2))
    axes = np.array(axes).ravel()

    for i, ax in enumerate(axes):
        if i < n:
            img = Image.open(paths[i])
            cmap = "gray" if img.mode == "L" else None
            ax.imshow(img, cmap=cmap)

            if labels is not None:
                ax.set_title(str(labels[i]), fontsize=8)

            w, h = img.size
            max_dim = max(h, w)
            ax.set_xlim(-0.5 + (w - max_dim) / 2, w - 0.5 + (max_dim - w) / 2)
            ax.set_ylim(h - 0.5 + (max_dim - h) / 2, -0.5 + (h - max_dim) / 2)
            ax.set_aspect("equal")
            ax.axis("off")
        else:
            ax.axis("off")

    fig.set_constrained_layout(True)
    plt.show()


def load_image_data(df, label_name="label", filepath="filepath", index="index", scale=False, flatten=False):
    imgs = [np.array(Image.open(fp)) for fp in df[filepath]]
    X = np.stack(imgs)
    if X.ndim == 3:
        X = X[:, :, :, np.newaxis]
    # Transpose from (N, H, W, C) to (N, C, H, W) for PyTorch Conv2d
    X = np.transpose(X, (0, 3, 1, 2))
    if scale:
        X = X / 255.0
    if flatten:
        X = X.reshape(X.shape[0], -1)

    y_raw = df[label_name].to_numpy()
    cn = np.unique(y_raw)
    cn_to_idx = {c: i for i, c in enumerate(cn)}
    y = np.array([cn_to_idx[c] for c in y_raw])

    idx = df[index].to_numpy()
    train_mask = idx == "train"
    test_mask = idx == "test"

    X = torch.from_numpy(X).float()
    y = torch.from_numpy(y).long()

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    return X, X_train, X_test, y, y_train, y_test, cn


def load_text_data(
    df,
    model,
    tokens_expr,
    label_expr,
    max_length=200,
    pad_idx=0,
    unknown_policy="drop",
    class_order="sorted",
):
    word_to_idx = model.wv.key_to_index

    if unknown_policy == "drop":
        def tokens_to_indices(tokens):
            idxs = [word_to_idx[t] for t in tokens if t in word_to_idx][:max_length]
            return idxs + [pad_idx] * (max_length - len(idxs))
    else:
        def tokens_to_indices(tokens):
            idxs = [word_to_idx.get(t, pad_idx) for t in tokens][:max_length]
            return idxs + [pad_idx] * (max_length - len(idxs))

    labels = df.select(label_expr.alias("label")).get_column("label").to_list()

    if class_order == "appearance":
        cn = list(dict.fromkeys(labels))
    else:
        cn = sorted(set(labels))

    label_to_idx = {c: i for i, c in enumerate(cn)}

    out = df.select(
        tokens_expr
        .map_elements(tokens_to_indices, return_dtype=pl.List(pl.Int64))
        .alias("indices"),
        label_expr
        .map_elements(lambda x: label_to_idx[x], return_dtype=pl.Int64)
        .alias("y"),
    )

    X = torch.tensor(out.get_column("indices").to_list(), dtype=torch.long)
    y = torch.tensor(out.get_column("y").to_list(), dtype=torch.long)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X, X_train, X_test, y, y_train, y_test, cn


def train_pytorch_text(model, optimizer, X_train, y_train, 
                       num_epochs=18, batch_size=32):
    model.train()
    n_samples = len(X_train)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(num_epochs):
        total_loss = 0
        indices = torch.randperm(n_samples)
        
        for i in range(0, n_samples, batch_size):
            batch_idx = indices[i:i+batch_size]
            X_batch = X_train[batch_idx]
            y_batch = y_train[batch_idx]
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / (n_samples // batch_size)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")



def train_pytorch(model, optimizer, X_train, y_train, num_epochs=20, batch_size=16):
    criterion = nn.CrossEntropyLoss()
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1:02d}, Loss: {avg_loss:.4f}")


class PyTorchOutput:
    def __init__(self, model, X, y, cn):
        self.model = model
        self.X = X
        self.y = y
        self.cn = cn
        self.model.eval()
        with torch.no_grad():
            self.logits = model(X)
            self.probs = torch.softmax(self.logits, dim=1)

    def score(self):
        pred = self.logits.argmax(dim=1)
        return (pred == self.y).float().mean().item()

    def predict(self):
        y_idx = self.y.numpy()
        pred_idx = self.logits.argmax(dim=1).numpy()
        return pl.DataFrame({
            "target_": [self.cn[i] for i in y_idx],
            "prediction_": [self.cn[i] for i in pred_idx]
        })

    def predict_proba(self):
        y_idx = self.y.numpy()
        pred_idx = self.logits.argmax(dim=1).numpy()
        probs = self.probs.numpy()
        max_probs = probs.max(axis=1)
        data = {
            "target_": [self.cn[i] for i in y_idx],
            "prediction_": [self.cn[i] for i in pred_idx],
            "prob_pred_": max_probs.tolist()
        }
        for i, name in enumerate(self.cn):
            data[str(name)] = probs[:, i].tolist()
        return pl.DataFrame(data)

    def confusion_matrix(self):
        y_idx = self.y.numpy()
        pred_idx = self.logits.argmax(dim=1).numpy()
        y_true = [self.cn[i] for i in y_idx]
        y_pred = [self.cn[i] for i in pred_idx]
        return ConfusionMatrixDisplay.from_predictions(y_true, y_pred, xticks_rotation="vertical")


def eval_pytorch(model, X, y, cn):
    return PyTorchOutput(model, X, y, cn)


def evaluate_text_model(model, X, y):
    model.eval()
    with torch.no_grad():
        outputs = model(X)
        predictions = outputs.argmax(dim=1)
        accuracy = (predictions == y).float().mean().item()
    return accuracy





import pandas as pd
import numpy as np
from plotnine import *
import matplotlib.pyplot as plt
import torch
import scipy
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import torch
from transformers import AutoProcessor, AutoImageProcessor, ViTModel, SiglipModel

from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split


import warnings
warnings.filterwarnings('ignore')
theme_set(theme_minimal())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ViTEmbedder:
    def __init__(self, model_name="google/vit-base-patch16-224", pooling="mean"):
        self.pooling = pooling.lower()
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name, use_fast=True)
        self.model = ViTModel.from_pretrained(model_name, add_pooling_layer=False).eval().to(self.device)
    
    @torch.inference_mode()
    def __call__(self, image_path):
        inputs = {k: v.to(self.device) for k, v in self.processor(images=Image.open(image_path).convert("RGB"), return_tensors="pt").items()}
        hidden = self.model(**inputs).last_hidden_state
        vec = torch.nn.functional.normalize(hidden[:, 0, :] if self.pooling == "cls" else hidden[:, 1:, :].mean(dim=1), p=2, dim=-1)
        return vec.squeeze(0).cpu().numpy()


class SigLIPEmbedder:
    def __init__(self, model_name="google/siglip-base-patch16-256", device=None):
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_name, use_fast=True)
        self.model = SiglipModel.from_pretrained(model_name).eval().to(self.device)
    
    @torch.inference_mode()
    def embed_image(self, image_path):
        inputs = self.processor(images=Image.open(image_path).convert("RGB"), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        vec = torch.nn.functional.normalize(self.model.get_image_features(**inputs), p=2, dim=-1)
        return vec.squeeze(0).cpu().numpy()

    @torch.inference_mode()
    def embed_text(self, text):
        inputs = self.processor(text=text, return_tensors="pt", padding="max_length")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        vec = torch.nn.functional.normalize(self.model.get_text_features(**inputs), p=2, dim=-1)
        return vec.squeeze(0).cpu().numpy()

    def score(self, vecs):
        similarity = np.dot(vecs[0], vecs[1])
        temperature = self.model.logit_scale.item()
        bias = self.model.logit_bias.item()
        logit = bias + similarity * np.exp(temperature)
        return scipy.special.expit(logit).item()


import torch
import numpy as np
from typing import Union, Sequence, List
from transformers import AutoTokenizer, AutoModel

class E5TextEmbedder:
    """
    Embeds text with intfloat/multilingual-e5-large.

    - Accepts a single string OR a sequence of strings.
    - Returns:
        * (D,) numpy array for a single input
        * (N, D) numpy array for multiple inputs
    - By default prefixes with "query: " (as requested).
    """

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-large",
        device: str | None = None,
        max_length: int = 512,
        prefix: str = "query: ",
        batch_size: int = 32,
    ):
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.max_length = max_length
        self.prefix = prefix
        self.batch_size = batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval().to(self.device)

    @staticmethod
    def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # last_hidden_state: (B, T, H), attention_mask: (B, T)
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # (B, T, 1)
        summed = (last_hidden_state * mask).sum(dim=1)                  # (B, H)
        counts = mask.sum(dim=1).clamp(min=1e-9)                        # (B, 1)
        return summed / counts

    def _as_list(self, texts: Union[str, Sequence[str]]) -> tuple[list[str], bool]:
        is_single = isinstance(texts, str)
        if is_single:
            return [texts], True

        # Handle common "sequence of strings" cases safely
        if not isinstance(texts, (list, tuple)):
            raise TypeError("texts must be a string or a sequence (list/tuple) of strings")

        if len(texts) == 0:
            raise ValueError("texts sequence is empty")

        if not all(isinstance(t, str) for t in texts):
            bad = [type(t).__name__ for t in texts if not isinstance(t, str)]
            raise TypeError(f"All items in texts must be strings. Found non-strings: {bad[:5]}")

        return list(texts), False

    @torch.inference_mode()
    def __call__(self, texts: Union[str, Sequence[str]]) -> np.ndarray:
        texts_list, is_single = self._as_list(texts)

        # Apply required E5 prefix (query mode)
        prefixed = [f"{self.prefix}{t}" for t in texts_list]

        all_vecs: List[np.ndarray] = []

        for i in range(0, len(prefixed), self.batch_size):
            batch = prefixed[i : i + self.batch_size]

            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            outputs = self.model(**inputs)
            pooled = self._mean_pool(outputs.last_hidden_state, inputs["attention_mask"])  # (B, H)
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)                # (B, H)

            all_vecs.append(normalized.cpu().numpy())

        vecs = np.vstack(all_vecs)  # (N, D)

        return vecs[0] if is_single else vecs


def dot_product(a: pl.Expr, b: pl.Expr, is_array: bool = False) -> pl.Expr:
    return (a * b).list.sum()



################################################################################
import geopandas as gpd
import polars as pl
import matplotlib.pyplot as plt

# All data is stored and returned in EPSG:4326 (lat/lon)
DEFAULT_CRS = "EPSG:4326"


def _gpd_to_pl(gdf, geometry_col="geometry"):
    """Convert GeoDataFrame to Polars DataFrame. Always stores in 4326."""
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError("gdf must be a GeoDataFrame")
    if geometry_col not in gdf.columns:
        raise ValueError(f"Missing geometry column '{geometry_col}'")
    if gdf.geometry.name != geometry_col:
        gdf = gdf.set_geometry(geometry_col)
    
    # Ensure output is in 4326
    if gdf.crs is not None and gdf.crs != DEFAULT_CRS:
        gdf = gdf.to_crs(DEFAULT_CRS)
    
    pdf = gdf.copy()
    pdf[geometry_col] = gdf.geometry.to_wkb()
    pl_df = pl.from_pandas(pdf).with_columns(pl.col(geometry_col).cast(pl.Binary))
    
    # Move geometry column to last position
    other_cols = [c for c in pl_df.columns if c != geometry_col]
    return pl_df.select(other_cols + [geometry_col])


def _pl_to_gpd(pl_df, geometry_col="geometry"):
    """Convert Polars DataFrame to GeoDataFrame. Assumes input is 4326."""
    if not isinstance(pl_df, pl.DataFrame):
        raise TypeError("pl_df must be a Polars DataFrame")
    if geometry_col not in pl_df.columns:
        raise ValueError(f"Missing geometry column '{geometry_col}'")
    
    pdf = pl_df.to_pandas()
    geom = gpd.GeoSeries.from_wkb(pdf[geometry_col], crs=DEFAULT_CRS)
    gdf = gpd.GeoDataFrame(pdf, geometry=geom, crs=DEFAULT_CRS)
    if gdf.geometry.name != geometry_col:
        gdf = gdf.rename_geometry(geometry_col)
    return gdf


class GeoPolars:
    def __new__(cls, *args, **kwargs):
        raise TypeError("GeoPolars is a static utility class and cannot be instantiated")

    @staticmethod
    def read_file(path, *, geometry_col="geometry", **kwargs):
        """Read a spatial file and return a Polars DataFrame in EPSG:4326."""
        gdf = gpd.read_file(path, **kwargs)
        if geometry_col != "geometry":
            gdf = gdf.rename_geometry(geometry_col)
        gdf = gdf.to_crs(DEFAULT_CRS)
        return _gpd_to_pl(gdf, geometry_col=geometry_col)

    @staticmethod
    def from_latlon(pl_df, *, lat="lat", lon="lon", geometry_col="geometry"):
        """Create geometry from lat/lon columns. Output is in EPSG:4326."""
        if geometry_col in pl_df.columns:
            raise ValueError(f"Column '{geometry_col}' already exists")

        lat_expr = lat if isinstance(lat, pl.Expr) else pl.col(lat)
        lon_expr = lon if isinstance(lon, pl.Expr) else pl.col(lon)

        tmp = pl_df.with_columns(
            lon_expr.cast(pl.Float64).alias("__gp_lon__"),
            lat_expr.cast(pl.Float64).alias("__gp_lat__"),
        )

        pdf = tmp.to_pandas()
        gdf = gpd.GeoDataFrame(
            pdf,
            geometry=gpd.points_from_xy(pdf["__gp_lon__"], pdf["__gp_lat__"]),
            crs=DEFAULT_CRS,
        )
        gdf = gdf.drop(columns=["__gp_lon__", "__gp_lat__"])
        
        out = _gpd_to_pl(gdf, geometry_col="geometry")
        if geometry_col != "geometry":
            out = out.rename({"geometry": geometry_col})
        return out

    @staticmethod
    def add_centroid(pl_df, *, geometry_col="geometry", lon_col="lon", lat_col="lat"):
        """Add centroid lat/lon columns. Centroids are calculated in 4326."""
        gdf = _pl_to_gpd(pl_df, geometry_col=geometry_col)
        cent = gdf.geometry.centroid

        return pl_df.with_columns(
            pl.Series(name=lon_col, values=cent.x.to_numpy()).cast(pl.Float64),
            pl.Series(name=lat_col, values=cent.y.to_numpy()).cast(pl.Float64),
        )

    @staticmethod
    def add_area(pl_df, *, crs=None, geometry_col="geometry", out_col="area"):
        """
        Add area column in square kilometers.
        
        Args:
            crs: CRS to use for area calculation (e.g., "EPSG:3857" for metric).
                 If None, calculates in 4326 (degrees²—usually not what you want).
        """
        gdf = _pl_to_gpd(pl_df, geometry_col=geometry_col)
        
        if crs is not None:
            gdf = gdf.to_crs(crs)

        areas = gdf.geometry.area.to_numpy() / 1_000_000
        return pl_df.with_columns(pl.Series(name=out_col, values=areas).cast(pl.Float64))

    @staticmethod
    def plot(
        pl_df,
        *,
        geometry_col="geometry",
        crs=None,
        label=None,
        color_by=None,
        cmap="Spectral_r",
        legend=False,
        figsize=(8, 10),
        point_markersize=10,
        polygon_edgecolor="black",
        polygon_linewidth=0.4,
        polygon_facecolor="lightgray",
        show=True,
        ax=None,
    ):
        """
        Plot geometries.
        
        Args:
            crs: CRS to project to for plotting. If None, plots in 4326.
        """
        gdf = _pl_to_gpd(pl_df, geometry_col=geometry_col)
        
        if crs is not None:
            gdf = gdf.to_crs(crs)

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=figsize)

        geom_type = gdf.geometry.geom_type
        is_polygon = geom_type.isin(["Polygon", "MultiPolygon"]).any()
        is_point = geom_type.isin(["Point", "MultiPoint"]).any()

        plot_kwargs = {}

        if color_by is not None:
            if isinstance(color_by, pl.Expr):
                vals = pl_df.select(color_by.alias("__color__")).get_column("__color__").to_list()
                gdf["__color__"] = vals
                plot_kwargs["column"] = "__color__"
            else:
                if color_by not in gdf.columns:
                    raise ValueError(f"Color column '{color_by}' not found")
                plot_kwargs["column"] = color_by

            plot_kwargs["legend"] = legend
            if cmap is not None:
                plot_kwargs["cmap"] = cmap

        if is_polygon:
            if "column" not in plot_kwargs:
                plot_kwargs["color"] = polygon_facecolor
            plot_kwargs.setdefault("edgecolor", polygon_edgecolor)
            plot_kwargs.setdefault("linewidth", polygon_linewidth)
            gdf.plot(ax=ax, **plot_kwargs)

        if is_point and not is_polygon:
            if "column" not in plot_kwargs:
                gdf.plot(ax=ax, markersize=point_markersize)
            else:
                gdf.plot(ax=ax, markersize=point_markersize, **plot_kwargs)

        if label is not None:
            if isinstance(label, pl.Expr):
                lbl = pl_df.select(label.alias("__label__")).get_column("__label__").to_list()
                gdf["__label__"] = lbl
                label_col = "__label__"
            else:
                label_col = label
                if label_col not in gdf.columns:
                    raise ValueError(f"Label column '{label_col}' not found")

            label_points = gdf.geometry if not is_polygon else gdf.geometry.centroid

            for x, y, t in zip(label_points.x, label_points.y, gdf[label_col]):
                if t is None:
                    continue
                ax.text(x, y, str(t), ha="center", va="center", fontsize=7)

        ax.set_axis_off()

        if show:
            plt.show()

        return ax

    @staticmethod
    def plot_layers(
        layers,
        *,
        geometry_col="geometry",
        crs=None,
        figsize=(8, 10),
        show=True,
        ax=None,
        defaults=None,
    ):
        """
        Plot multiple layers on the same axes.
        
        Args:
            crs: CRS to project all layers to for plotting. If None, plots in 4326.
        """
        if not isinstance(layers, (list, tuple)) or len(layers) == 0:
            raise ValueError("layers must be a non-empty list/tuple")

        if defaults is None:
            defaults = {}

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=figsize)

        for item in layers:
            if isinstance(item, tuple) and len(item) == 2:
                layer_df, opts = item
                if not isinstance(opts, dict):
                    raise TypeError("options_dict must be a dict")
            else:
                layer_df, opts = item, {}

            merged = dict(defaults)
            merged.update(opts)

            GeoPolars.plot(
                layer_df,
                geometry_col=merged.get("geometry_col", geometry_col),
                crs=merged.get("crs", crs),
                label=merged.get("label", None),
                color_by=merged.get("color_by", None),
                cmap=merged.get("cmap", None),
                legend=merged.get("legend", False),
                figsize=merged.get("figsize", figsize),
                point_markersize=merged.get("point_markersize", 10),
                polygon_edgecolor=merged.get("polygon_edgecolor", "black"),
                polygon_linewidth=merged.get("polygon_linewidth", 0.4),
                polygon_facecolor=merged.get("polygon_facecolor", "lightgray"),
                show=False,
                ax=ax,
            )

        ax.set_axis_off()
        if show:
            plt.show()
        return ax

    @staticmethod
    def sjoin(
        left,
        right,
        *,
        geometry_col="geometry",
        crs=None,
        predicate="intersects",
        how="inner",
        lsuffix="_left",
        rsuffix="_right",
        **kwargs,
    ):
        """
        Spatial join between two DataFrames.
        
        Args:
            crs: CRS to use for the join operation. If None, joins in 4326.
        """
        gleft = _pl_to_gpd(left, geometry_col=geometry_col)
        gright = _pl_to_gpd(right, geometry_col=geometry_col)

        if crs is not None:
            gleft = gleft.to_crs(crs)
            gright = gright.to_crs(crs)

        joined = gpd.sjoin(
            gleft,
            gright,
            how=how,
            predicate=predicate,
            lsuffix=lsuffix,
            rsuffix=rsuffix,
            **kwargs,
        )

        # Convert back to 4326 before returning
        if crs is not None:
            joined = joined.to_crs(DEFAULT_CRS)

        result = _gpd_to_pl(joined, geometry_col=geometry_col)
        
        # Remove lsuffix from column names
        rename_map = {c: c.removesuffix("_" + lsuffix) for c in result.columns if c.endswith(lsuffix)}
        if rename_map:
            result = result.rename(rename_map)
        
        return result

    @staticmethod
    def sjoin_nearest(
        left,
        right,
        *,
        geometry_col="geometry",
        crs=None,
        how="inner",
        max_distance=None,
        distance_col=None,
        lsuffix="left",
        rsuffix="right",
        **kwargs,
    ):
        """
        Nearest spatial join between two DataFrames.
        
        Args:
            crs: CRS to use for the join and distance calculation. 
                 Use a metric CRS (e.g., "EPSG:3857") for meaningful distances.
        """
        gleft = _pl_to_gpd(left, geometry_col=geometry_col)
        gright = _pl_to_gpd(right, geometry_col=geometry_col)

        if crs is not None:
            gleft = gleft.to_crs(crs)
            gright = gright.to_crs(crs)

        joined = gpd.sjoin_nearest(
            gleft,
            gright,
            how=how,
            max_distance=max_distance,
            distance_col=distance_col,
            lsuffix=lsuffix,
            rsuffix=rsuffix,
            **kwargs,
        )

        # Convert back to 4326 before returning
        if crs is not None:
            joined = joined.to_crs(DEFAULT_CRS)

        result = _gpd_to_pl(joined, geometry_col=geometry_col)
        
        # Remove lsuffix from column names
        rename_map = {c: c.removesuffix("_" + lsuffix) for c in result.columns if c.endswith(lsuffix)}
        if rename_map:
            result = result.rename(rename_map)
        
        return result

    @staticmethod
    def explore(
        pl_df,
        *,
        geometry_col="geometry",
        column=None,
        tooltip=None,
        tiles="CartoDB positron",
        cmap="Spectral_r",
        style_kwds=None,
        color_identity=False,
        default_color="#808000",
        **kwargs,
    ):
        """Interactive map visualization. Always displays in EPSG:4326."""
        gdf = _pl_to_gpd(pl_df, geometry_col=geometry_col)
        # Always in 4326 for web maps

        if style_kwds is None:
            style_kwds = {}

        col_name = None
        if column is not None:
            if isinstance(column, pl.Expr):
                gdf["__gp_color__"] = pl_df.select(column.alias("__gp_color__")).get_column("__gp_color__").to_list()
                col_name = "__gp_color__"
            else:
                col_name = column
                if col_name not in gdf.columns:
                    raise ValueError(f"Column '{col_name}' not found for coloring")

        tooltip_cols = None
        if tooltip is not None:
            if isinstance(tooltip, (list, tuple)):
                tooltip_cols = []
                for t in tooltip:
                    if isinstance(t, pl.Expr):
                        # Extract name from expression's metadata or use root name
                        name = t.meta.output_name()
                        gdf[name] = pl_df.select(t.alias(name)).get_column(name).to_list()
                        tooltip_cols.append(name)
                    else:
                        if t not in gdf.columns:
                            raise ValueError(f"Tooltip column '{t}' not found")
                        tooltip_cols.append(t)
            else:
                if isinstance(tooltip, pl.Expr):
                    name = tooltip.meta.output_name()
                    gdf[name] = pl_df.select(tooltip.alias(name)).get_column(name).to_list()
                    tooltip_cols = [name]
                else:
                    if tooltip not in gdf.columns:
                        raise ValueError(f"Tooltip column '{tooltip}' not found")
                    tooltip_cols = tooltip

        if col_name is None:
            sk = dict(style_kwds)
            sk.setdefault("style_function", lambda feat, c=default_color: {"color": c, "fillColor": c})
            return gdf.explore(
                column=None,
                tooltip=tooltip_cols,
                tiles=tiles,
                cmap=cmap,
                style_kwds=sk,
                **kwargs,
            )

        if color_identity:
            sk = dict(style_kwds)

            radius = sk.get("radius", 10)
            fill_opacity = sk.get("fillOpacity", 0.8)
            weight = sk.get("weight", 1)

            user_style_fn = sk.get("style_function", None)

            def _identity_style(feat, cn=col_name):
                props = feat.get("properties", {})
                c = props.get(cn, default_color)
                base = {
                    "fillColor": c,
                    "color": c,
                    "radius": radius,
                    "fillOpacity": fill_opacity,
                    "weight": weight,
                }
                if callable(user_style_fn):
                    out = user_style_fn(feat)
                    if isinstance(out, dict):
                        base.update(out)
                return base

            sk["style_function"] = _identity_style

            return gdf.explore(
                column=None,
                tooltip=tooltip_cols,
                tiles=tiles,
                cmap=cmap,
                style_kwds=sk,
                **kwargs,
            )

        return gdf.explore(
            column=col_name,
            tooltip=tooltip_cols,
            tiles=tiles,
            cmap=cmap,
            style_kwds=style_kwds,
            **kwargs,
        )
