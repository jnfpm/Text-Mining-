# research: level-1 stacker on cached views + fingerprint, honest offset-tuned macro F1
# usage: python stack.py A,B[,C,knn30_0.05_2] [lr] [leaves] [iters] [--submit name]
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
from sklearn.base import clone

DATA = Path("C:/Users/CíceroSantos/text_mining_project/Text-Mining-/data")
CACHE = DATA / "cache" / "ensemble"
CLASSES = np.array(["country", "misc", "pop", "rap", "rb", "rock"])
y = np.load(CACHE / "y.npy")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
views = args[0].split(",")
lr = float(args[1]) if len(args) > 1 else 0.05
leaves = int(args[2]) if len(args) > 2 else 31
iters = int(args[3]) if len(args) > 3 else 800
submit = sys.argv[sys.argv.index("--submit") + 1] if "--submit" in sys.argv else None
no_f = "--nof" in sys.argv
feat = sys.argv[sys.argv.index("--feat") + 1] if "--feat" in sys.argv else "F"
invf1 = "--invf1" in sys.argv


def load(split):
    parts = []
    for v in views:
        a = np.load(CACHE / f"{v}_{'oof' if split == 'train' else 'test'}.npy")
        parts.append(pd.DataFrame(a, columns=[f"{v}_{i}" for i in range(a.shape[1])]))
    if not no_f:
        parts.append(pd.read_pickle(CACHE / f"{feat}_{split}.pkl").reset_index(drop=True))
    return pd.concat(parts, axis=1)


def fast_macro_f1(y_true, y_pred, k=6):
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    return np.mean(2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1))


def tune_offsets(logP, y_true, grid=np.linspace(-2, 2, 81), rounds=2):
    b = np.zeros(logP.shape[1]); best = fast_macro_f1(y_true, logP.argmax(1))
    for _ in range(rounds):
        for c in range(logP.shape[1]):
            for v in grid:
                trial = b.copy(); trial[c] = v
                f = fast_macro_f1(y_true, (logP + trial).argmax(1))
                if f > best:
                    best, b = f, trial
    return b


t = time.time()
Z = load("train")
stacker = HistGradientBoostingClassifier(learning_rate=lr, max_iter=iters, max_leaf_nodes=leaves,
                                         l2_regularization=1.0, early_stopping=True, random_state=42)
w = None
if invf1:
    first = np.load(CACHE / f"{views[0]}_oof.npy")
    gf1 = f1_score(y, first.argmax(1), average=None)
    w = (1 / np.maximum(gf1, 0.1))[y]
P = cross_val_predict(stacker, Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=1),
                      method="predict_proba", n_jobs=5, params={"sample_weight": w} if invf1 else None)
logP = np.log(np.clip(P, 1e-9, 1))
honest = np.zeros(len(y), int)
for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(logP, y):
    honest[va] = (logP[va] + tune_offsets(logP[tr], y[tr])).argmax(1)
tag = "+".join(views) + ("" if no_f else "+" + feat) + ("+invf1" if invf1 else "")
print(f"{tag} lr={lr} leaves={leaves}: argmax {fast_macro_f1(y, logP.argmax(1)):.4f}  "
      f"offsets {fast_macro_f1(y, honest):.4f}  cols={Z.shape[1]} ({time.time()-t:.0f}s)", flush=True)
np.save(CACHE / f"stackP_{tag}.npy", P.astype(np.float32))
print("per genre", np.round(f1_score(y, honest, average=None), 3))

if submit:
    offsets = tune_offsets(logP, y) * (0 if "--plain" in sys.argv else 1)
    final = clone(stacker).fit(Z, y, sample_weight=w)
    logT = np.log(np.clip(final.predict_proba(load("test")), 1e-9, 1))
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])
    sub = pd.DataFrame({"id": test["id"], "tag": CLASSES[(logT + offsets).argmax(1)]})
    out = Path(__file__).parent / f"sub_{submit}.csv"
    sub.to_csv(out, index=False)
    print("saved", out, sub.tag.value_counts(normalize=True).round(3).to_dict())
