"""Question-type and resume-category classifiers: model comparison, tuning, evaluation."""
from __future__ import annotations
import json
import re
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import hstack, csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from .config import MODEL_DIR, REPORT_DIR, SEED, QUESTION_TYPES

_CUES = {
    "behavioral": r"\b(tell me about a time|describe a (?:time|situation)|give (?:me )?an example|time when you|situation where|occasion when|experience where)\b",
    "project": r"\b(your (?:\w+ ){0,2}project|in (?:the|your) project|your capstone|you built|your contribution|on your resume)\b",
    "hr": r"\b(yourself|salary|strengths?|weakness|why (?:do you want|should we hire)|five years|our company|notice period|motivat)",
    "scenario": r"\b(what would you do|imagine|suppose|scenario|how would you (?:handle|respond|investigate|approach)|your (?:model|team|query|pipeline|dashboard|api|manager|client)\b.*\b(?:fails?|drops?|slow|disagree|missing|stops?)|if (?:you|your))\b",
    "technical": r"\b(difference between|explain how|what is|how does|how would you|compare|algorithm|complexity|architecture|optimi[sz]e|debug)\b",
}


class CueFeatures(BaseEstimator, TransformerMixin):
    """Hand-made features: length, question mark, first-person words, regex cues."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for q in X:
            ql = q.lower()
            rows.append([len(q.split()) / 30.0, float(ql.count(" you") > 0), float("your" in ql), float("?" in q),
                         *[float(bool(re.search(p, ql))) for p in _CUES.values()]])
        return csr_matrix(np.array(rows))


def _features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
        ("cue", CueFeatures()),
    ])


def _candidates(n_classes: int):
    """name -> (estimator, param_grid)"""
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced"), {"clf__C": [0.5, 2, 10]}),
        "Linear SVM": (LinearSVC(class_weight="balanced"), {"clf__C": [0.1, 0.5, 1, 2]}),
        "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=2), {"clf__n_estimators": [150, 300], "clf__max_depth": [None, 30]}),
        "XGBoost": (XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", random_state=SEED, n_jobs=2, verbosity=0),
                    {"clf__n_estimators": [100, 200], "clf__max_depth": [3, 6], "clf__learning_rate": [0.2]}),
        "Neural Net (MLP)": (MLPClassifier(max_iter=400, random_state=SEED, early_stopping=True), {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": [1e-4, 1e-2]}),
    }


def _metrics(y_true, y_pred, labels):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return dict(accuracy=float(accuracy_score(y_true, y_pred)), precision=float(p), recall=float(r), f1=float(f))


def _pipe(make_features, est):
    # feature selection (chi-square, k tuned together with the model; k="all" = no selection)
    return Pipeline([("feat", make_features()), ("select", SelectKBest(chi2, k="all")), ("clf", est)])


def compare_and_tune(X_train, y_train, X_test, y_test, labels, make_features, tag: str, cv: int = 5, seed: int = SEED, cv_splits=None, k_grid=("all", 500)):
    le = LabelEncoder().fit(labels)
    ytr, yte = le.transform(y_train), le.transform(y_test)
    skf = cv_splits if cv_splits is not None else StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    results, fitted = [], {}
    for name, (est, grid) in _candidates(len(labels)).items():
        t0 = time.time()
        base = _pipe(make_features, est)
        base.fit(X_train, ytr)
        base_m = _metrics(yte, base.predict(X_test), labels)
        grid = dict(grid, select__k=list(k_grid))
        gs = GridSearchCV(_pipe(make_features, est), grid, cv=skf, scoring="f1_macro", n_jobs=1, refit=True)
        gs.fit(X_train, ytr)
        tuned_m = _metrics(yte, gs.predict(X_test), labels)
        results.append(dict(model=name, baseline_f1=base_m["f1"], cv_f1=float(gs.best_score_), best_params={k.replace("clf__", ""): (list(v) if isinstance(v, tuple) else v) for k, v in gs.best_params_.items()},
                            selected_features=str(gs.best_params_.get("select__k")),
                            seconds=round(time.time() - t0, 1), **{f"test_{k}": v for k, v in tuned_m.items()}))
        fitted[name] = gs.best_estimator_
        print(f"[{tag}] {name:22s} base F1={base_m['f1']:.3f}  cv F1={gs.best_score_:.3f}  test F1={tuned_m['f1']:.3f}  ({time.time()-t0:.0f}s)")
    res = pd.DataFrame(results).sort_values(["cv_f1", "test_f1"], ascending=False).reset_index(drop=True)
    best_name = res.loc[0, "model"]       # choose by CV (not by test) to avoid test leakage
    return res, best_name, fitted, le


def plot_confusion(y_true, y_pred, labels, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(1.2 * len(labels) + 3, 1.0 * len(labels) + 2.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_model_comparison(res: pd.DataFrame, path, title):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(res)); w = 0.27
    ax.bar(x - w, res["baseline_f1"], w, label="Baseline (test)")
    ax.bar(x, res["cv_f1"], w, label="Tuned (CV)")
    ax.bar(x + w, res["test_f1"], w, label="Tuned (test)")
    ax.set_xticks(x); ax.set_xticklabels(res["model"], rotation=20, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1"); ax.set_title(title); ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# ----------------------------------------------------------------- question classifier
def train_question_classifier(data: dict, save: bool = True) -> dict:
    qb, tq = data["questions"], data["train_questions"]
    qb_tr, qb_te = train_test_split(qb, test_size=0.4, stratify=qb["type"], random_state=SEED)
    tq = tq[["question", "type"]].copy(); tq["hand"] = False
    h = qb_tr[["question", "type"]].copy(); h["hand"] = True
    train = pd.concat([tq, h], ignore_index=True).drop_duplicates("question").reset_index(drop=True)
    test = qb_te[["question", "type"]]
    # Cross-validation folds are drawn ONLY from the hand-written questions (template rows always stay in
    # the training side).  Otherwise CV would score near 100% by memorising the templates.
    hand_idx = np.where(train["hand"].values)[0]
    tmpl_idx = np.where(~train["hand"].values)[0]
    skf_h = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    splits = [(np.concatenate([tmpl_idx, hand_idx[a]]), hand_idx[b]) for a, b in skf_h.split(hand_idx, train["type"].values[hand_idx])]
    res, best, fitted, le = compare_and_tune(train["question"].tolist(), train["type"].tolist(), test["question"].tolist(), test["type"].tolist(),
                                            QUESTION_TYPES, _features, "question", cv_splits=splits)
    best_model = fitted[best]
    pred = le.inverse_transform(best_model.predict(test["question"].tolist()))
    REPORT_DIR.mkdir(exist_ok=True, parents=True)
    plot_confusion(test["type"], pred, QUESTION_TYPES, REPORT_DIR / "question_confusion_matrix.png", f"Question classifier ({best}) - held-out test")
    plot_model_comparison(res, REPORT_DIR / "question_model_comparison.png", "Question-type classification: model comparison")
    report = classification_report(test["type"], pred, labels=QUESTION_TYPES, output_dict=True, zero_division=0)
    errors = [dict(question=q, actual=a, predicted=p) for q, a, p in zip(test["question"], test["type"], pred) if a != p]
    # refit final model on train + test for deployment
    all_df = pd.concat([train, test], ignore_index=True)
    final = clone(fitted[best])                    # same features, selection k and hyper-parameters as the tuned model
    final.fit(all_df["question"].tolist(), le.transform(all_df["type"]))
    out = dict(best_model=best, n_train=len(train), n_test=len(test), results=res.to_dict(orient="records"), report=report,
               confusion_labels=QUESTION_TYPES, classes=list(le.classes_), errors=errors)
    if save:
        joblib.dump({"pipeline": final, "le": le}, MODEL_DIR / "question_classifier.joblib")
        (REPORT_DIR / "question_classifier_metrics.json").write_text(json.dumps(out, indent=2, default=str))
        res.to_csv(REPORT_DIR / "question_model_comparison.csv", index=False)
    return out


# ----------------------------------------------------------------- resume classifier
def _resume_features():
    return FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=20000))])


def train_resume_classifier(data: dict, save: bool = True) -> dict:
    df = data["resumes"]
    if data.get("external_resumes") is not None:
        df = pd.concat([df, data["external_resumes"]], ignore_index=True)
    labels = sorted(df["category"].unique())
    tr, te = train_test_split(df, test_size=0.2, stratify=df["category"], random_state=SEED)
    res, best, fitted, le = compare_and_tune(tr["text"].tolist(), tr["category"].tolist(), te["text"].tolist(), te["category"].tolist(),
                                            labels, _resume_features, "resume", cv=4, k_grid=("all", 1500))
    pred = le.inverse_transform(fitted[best].predict(te["text"].tolist()))
    plot_confusion(te["category"], pred, labels, REPORT_DIR / "resume_confusion_matrix.png", f"Resume category ({best}) - held-out test")
    plot_model_comparison(res, REPORT_DIR / "resume_model_comparison.png", "Resume-category classification: model comparison")
    report = classification_report(te["category"], pred, labels=labels, output_dict=True, zero_division=0)
    final = clone(fitted[best])
    final.fit(df["text"].tolist(), le.transform(df["category"]))
    out = dict(best_model=best, n_train=len(tr), n_test=len(te), results=res.to_dict(orient="records"), report=report, classes=list(le.classes_))
    if save:
        joblib.dump({"pipeline": final, "le": le}, MODEL_DIR / "resume_classifier.joblib")
        (REPORT_DIR / "resume_classifier_metrics.json").write_text(json.dumps(out, indent=2, default=str))
        res.to_csv(REPORT_DIR / "resume_model_comparison.csv", index=False)
    return out


# ----------------------------------------------------------------- inference helpers
_LOADED = {}


def _load(name):
    if name not in _LOADED:
        _LOADED[name] = joblib.load(MODEL_DIR / f"{name}.joblib")
    return _LOADED[name]


def predict_question_type(question: str):
    m = _load("question_classifier")
    pipe, le = m["pipeline"], m["le"]
    X = [question]
    clf = pipe.named_steps["clf"]
    if hasattr(pipe, "predict_proba"):
        try:
            proba = pipe.predict_proba(X)[0]
            i = int(np.argmax(proba)); return le.classes_[i], float(proba[i])
        except Exception:
            pass
    dec = pipe.decision_function(X)[0] if hasattr(pipe, "decision_function") else None
    lab = le.inverse_transform(pipe.predict(X))[0]
    conf = 0.0
    if dec is not None:
        e = np.exp(dec - np.max(dec)); conf = float(e.max() / e.sum())
    return lab, conf


def predict_resume_category(text: str, top_k: int = 3):
    m = _load("resume_classifier")
    pipe, le = m["pipeline"], m["le"]
    try:
        proba = pipe.predict_proba([text])[0]
    except Exception:
        dec = pipe.decision_function([text])[0]; e = np.exp(dec - dec.max()); proba = e / e.sum()
    idx = np.argsort(-proba)[:top_k]
    return [(le.classes_[i], float(proba[i])) for i in idx]
