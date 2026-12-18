# research: NMF topic proportions as extra unsupervised features (no labels used, so no folds needed)
import sys, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from views import train, test, CACHE, clean_words

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
t = time.time()
v = TfidfVectorizer(min_df=20, max_df=0.5, stop_words="english", sublinear_tf=True,
                    token_pattern=r"(?u)\b[a-z][a-z']+\b", max_features=30000, dtype=np.float32)
X = v.fit_transform(train.lyrics.map(clean_words)); Xt = v.transform(test.lyrics.map(clean_words))
nmf = NMF(n_components=N, init="nndsvda", max_iter=200, random_state=42)
W = nmf.fit_transform(X); Wt = nmf.transform(Xt)
np.save(CACHE / f"nmf{N}_oof.npy", W.astype(np.float32)); np.save(CACHE / f"nmf{N}_test.npy", Wt.astype(np.float32))
words = v.get_feature_names_out()
for k in range(0, N, max(1, N // 8)):
    print(k, " ".join(words[np.argsort(-nmf.components_[k])[:8]]))
print("nmf", N, f"{time.time()-t:.0f}s")
