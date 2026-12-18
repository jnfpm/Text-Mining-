# research: nearest-neighbour genre votes on lyrics (out-of-fold), cached like the other views
import sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from views import train, test, y, FOLDS, CACHE, clean_words, CLASSES

K = int(sys.argv[1]) if len(sys.argv) > 1 else 30
MAXDF = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
NG = int(sys.argv[3]) if len(sys.argv) > 3 else 2
TAG = f"knn{K}_{MAXDF}_{NG}"


def votes(Q, R, r_labels, chunk=2000):
    n = Q.shape[0]
    out = np.zeros((n, len(CLASSES) * 2 + 3), np.float32)
    RT = R.T.tocsr()
    for s in range(0, n, chunk):
        S = (Q[s:s + chunk] @ RT).toarray()
        idx = np.argpartition(-S, K, axis=1)[:, :K]
        sims = np.take_along_axis(S, idx, 1)
        labs = r_labels[idx]
        order = np.argsort(-sims, 1)
        sims = np.take_along_axis(sims, order, 1); labs = np.take_along_axis(labs, order, 1)
        block = out[s:s + chunk]
        for c in range(len(CLASSES)):
            block[:, c] = (sims * (labs == c)).sum(1) / np.maximum(sims.sum(1), 1e-6)
            block[:, 6 + c] = (sims[:, :5] * (labs[:, :5] == c)).sum(1)  # top-5 raw similarity mass
        block[:, 12] = sims[:, 0]
        block[:, 13] = sims[:, :5].mean(1)
        block[:, 14] = labs[:, 0]
    return out


t = time.time()
v = TfidfVectorizer(ngram_range=(1, NG), min_df=2, max_df=MAXDF, sublinear_tf=True,
                    token_pattern=r"(?u)\b\w[\w']*\b", dtype=np.float32)
X = v.fit_transform(train.lyrics.map(clean_words)); Xt = v.transform(test.lyrics.map(clean_words))
print(TAG, X.shape, X.nnz, f"{time.time()-t:.0f}s", flush=True)

jobs = [(X[va], X[tr], y[tr]) for tr, va in FOLDS] + [(Xt, X, y)]
res = Parallel(n_jobs=6)(delayed(votes)(q, r, lab) for q, r, lab in jobs)
oof = np.zeros((len(y), res[0].shape[1]), np.float32)
for (tr, va), r in zip(FOLDS, res[:5]):
    oof[va] = r
np.save(CACHE / f"{TAG}_oof.npy", oof); np.save(CACHE / f"{TAG}_test.npy", res[5])
print(TAG, "vote macro F1", round(f1_score(y, oof[:, :6].argmax(1), average="macro"), 4),
      "top1 F1", round(f1_score(y, oof[:, 14].astype(int), average="macro"), 4), f"{time.time()-t:.0f}s")
