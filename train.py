import json, joblib, itertools
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from utils import CAT, TARGET, zeros_to_nan

OUT = Path("artifacts"); OUT.mkdir(exist_ok=True)
df = zeros_to_nan(pd.read_csv("data/heart.csv"))
X, y = df.drop(columns=TARGET), df[TARGET]
NUM = [c for c in X.columns if c not in CAT]

X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.2, stratify=y_tmp, random_state=42)

prep = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), NUM),
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), CAT),
])
Xtr = prep.fit_transform(X_tr); Xval = prep.transform(X_val); Xte = prep.transform(X_test)
Xtr, ytr = SMOTE(random_state=42).fit_resample(Xtr, y_tr)

best = {"acc": 0}
for lr, units in itertools.product([0.01, 0.001], [(64, 32), (128, 64, 32)]):
    m = MLPClassifier(hidden_layer_sizes=units, learning_rate_init=lr, alpha=1e-3,
                      early_stopping=True, n_iter_no_change=10, max_iter=300, random_state=42)
    m.fit(Xtr, ytr)
    acc = m.score(Xval, y_val)
    print(f"lr={lr} units={units} val_acc={acc:.3f}")
    if acc > best["acc"]: best = dict(acc=acc, model=m, lr=lr, units=units)

model = best["model"]
y_pred = model.predict(Xte)

joblib.dump(model, OUT / "model.joblib")
joblib.dump(prep, OUT / "preprocessor.joblib")
json.dump({
    "num_cols": NUM, "cat_cols": CAT,
    "num_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in NUM},
    "baseline": {**{c: float(X[c].median()) for c in NUM}, **{c: X[c].mode()[0] for c in CAT}},
    "cat_options": {c: sorted(X[c].unique().tolist()) for c in CAT},
    "test_report": classification_report(y_test, y_pred, output_dict=True),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
}, open(OUT / "meta.json", "w"), indent=2)
print("OK -> artifacts/")