# research: character-view variants; one vectorisation, several SVM C values
import sys, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from views import train, test, svm_view

analyzer, lo, hi, maxf = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
t = time.time()
v = TfidfVectorizer(analyzer=analyzer, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True,
                    min_df=5, max_df=0.9, max_features=maxf, dtype=np.float32)
X = v.fit_transform(train.lyrics); Xt = v.transform(test.lyrics)
print(analyzer, lo, hi, X.shape, X.nnz, f"{time.time()-t:.0f}s", flush=True)
for c in [0.05, 0.1, 0.2]:
    svm_view(f"C_{analyzer}{lo}{hi}_{c}", X, Xt, C=c)
