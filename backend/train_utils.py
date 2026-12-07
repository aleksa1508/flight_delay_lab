from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import numpy as np
import config as cfg
import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder

def best_f1_threshold(y, probabilities):
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    if len(thresholds) == 0:
        return 0.5
    scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.nanargmax(scores))])


def build_model(name, params):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if name == "Dummy":
        return make_pipeline(imputer, DummyClassifier(strategy="prior"))
    if name == "LogReg":
        return make_pipeline(imputer, StandardScaler(),
        LogisticRegression(C=params["C"], max_iter=1000, class_weight="balanced", random_state=cfg.RANDOM_STATE, solver="lbfgs"))
    if name == "DecisionTree":
        return make_pipeline(imputer,DecisionTreeClassifier(**params, class_weight="balanced", random_state=cfg.RANDOM_STATE))
    return make_pipeline(imputer,
        RandomForestClassifier(**params, n_jobs=-1, oob_score=True, class_weight="balanced", random_state=cfg.RANDOM_STATE))