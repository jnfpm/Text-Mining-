# research: view T = only the text inside [brackets] (section headers: performers, producers, sections)
import re, sys, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import views
from views import train, test, svm_view

def headers(s):
    return " \n ".join(re.findall(r"\[([^\]]*)\]", s))

t = time.time()
h_tr = train.lyrics.map(headers); h_te = test.lyrics.map(headers)
print("songs with headers", (h_tr.str.len() > 0).mean().round(3), (h_te.str.len() > 0).mean().round(3))
v = TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w[\w'.&$-]*\b", dtype=np.float32)
X = v.fit_transform(h_tr); Xt = v.transform(h_te)
print("T", X.shape, f"{time.time()-t:.0f}s", flush=True)
svm_view("T", X, Xt, C=float(sys.argv[2]) if len(sys.argv) > 2 else 0.3)
