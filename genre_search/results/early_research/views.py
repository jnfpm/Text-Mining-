# research: build one level-0 view and cache its out-of-fold and test scores
import re, sys, time, unicodedata
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

DATA = Path("C:/Users/CíceroSantos/text_mining_project/Text-Mining-/data")
CACHE = DATA / "cache" / "ensemble"
CACHE.mkdir(parents=True, exist_ok=True)
SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
TAG_RE = re.compile(r"\[[^\]]*\]")

train = pd.read_csv(DATA / "train.csv", usecols=["lyrics", "tag"])
test = pd.read_csv(DATA / "test.csv", usecols=["id", "lyrics"])
train["lyrics"] = train["lyrics"].fillna("")
test["lyrics"] = test["lyrics"].fillna("")
CLASSES = np.sort(train["tag"].unique())
y = np.searchsorted(CLASSES, train["tag"].values)
np.save(CACHE / "y.npy", y)
FOLDS = list(CV.split(np.zeros(len(y)), y))


def clean_words(s):
    s = unicodedata.normalize("NFKC", s).replace("\u0435", "e")
    s = s.lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")
    return TAG_RE.sub(" ", s)


def fit_fold(model, X, tr, va):
    m = clone(model).fit(X[tr], y[tr])
    return va, m.decision_function(X[va])


def svm_view(name, X_tr, X_te, C=0.1, jobs=5):
    t = time.time()
    model = LinearSVC(C=C, class_weight="balanced")
    oof = np.zeros((len(y), len(CLASSES)), np.float32)
    out = Parallel(n_jobs=jobs)(delayed(fit_fold)(model, X_tr, tr, va) for tr, va in FOLDS)
    for va, s in out:
        oof[va] = s
    te = clone(model).fit(X_tr, y).decision_function(X_te)
    save(name, oof, te, t)


def save(name, oof, te, t):
    from sklearn.metrics import f1_score
    np.save(CACHE / f"{name}_oof.npy", oof.astype(np.float32))
    np.save(CACHE / f"{name}_test.npy", np.asarray(te, np.float32))
    f = f1_score(y, oof.argmax(1), average="macro")
    print(f"{name}: oof macro F1 {f:.4f} ({time.time() - t:.0f}s)", flush=True)


view = sys.argv[1]
t0 = time.time()
if view == "A":
    v = TfidfVectorizer(ngram_range=(1, 2), binary=True, min_df=3, max_df=0.9,
                        token_pattern=r"(?u)\b\w[\w']*\b", dtype=np.float32)
    a_tr = train.lyrics.map(clean_words); a_te = test.lyrics.map(clean_words)
    X = v.fit_transform(a_tr); Xt = v.transform(a_te)
    print("A", X.shape, f"{time.time()-t0:.0f}s", flush=True)
    svm_view("A", X, Xt)
elif view == "B":
    v = TfidfVectorizer(lowercase=False, token_pattern=r"[^\s\[\]]+", sublinear_tf=True,
                        min_df=3, max_df=0.9, dtype=np.float32)
    X = v.fit_transform(train.lyrics); Xt = v.transform(test.lyrics)
    print("B", X.shape, f"{time.time()-t0:.0f}s", flush=True)
    svm_view("B", X, Xt)
elif view == "C":
    # character n-grams on the raw text: spelling, slang, typing habits
    v = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True,
                        min_df=5, max_df=0.9, max_features=1_500_000, dtype=np.float32)
    X = v.fit_transform(train.lyrics); Xt = v.transform(test.lyrics)
    print("C", X.shape, X.nnz, f"{time.time()-t0:.0f}s", flush=True)
    svm_view("C", X, Xt, jobs=5)
elif view == "F":
    sys.path.insert(0, str(Path(__file__).parent))
    from fingerprint import fingerprint
    F_tr = pd.DataFrame([fingerprint(s) for s in train.lyrics])
    F_te = pd.DataFrame([fingerprint(s) for s in test.lyrics])
    F_tr.to_pickle(CACHE / "F_train.pkl"); F_te.to_pickle(CACHE / "F_test.pkl")
    print("F", F_tr.shape, f"{time.time()-t0:.0f}s")
