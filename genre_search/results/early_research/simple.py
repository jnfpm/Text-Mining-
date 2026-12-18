# research: the current simple model's pieces: view P (phrases SVM) and the 16 song features (S16)
import re, sys, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from views import train, test, svm_view, CACHE

def clean(text):
    return re.sub(r"\[[^\]\n]*\]", " ", text)

def song_features(text):
    body = re.sub(r"\[[^\]\n]*\]", " ", text)
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    words = body.lower().split()
    n = max(1, len(lines))
    return {
        "words": len(words), "characters per line": sum(map(len, lines)) / n,
        "distinct word share": len(set(words)) / max(1, len(words)),
        "repeated lines": (len(lines) - len(set(lines))) / n, "blank breaks": text.count("\n\n"),
        "capital start": sum(s[0].isupper() for s in lines) / n,
        "punctuated end": sum(s[-1] in ".,!?;:" for s in lines) / n,
        "section markers": text.count("["), "verse markers": text.lower().count("[verse"),
        "hook markers": text.lower().count("[hook"), "chorus markers": text.lower().count("[chorus"),
        "non-ASCII share": len(re.findall(r"[^\x00-\x7f]", body)) / max(1, len(body)),
        "questions": body.count("?") / n, "exclamations": body.count("!") / n,
        "periods": body.count(".") / n, "commas": body.count(",") / n,
    }

t = time.time()
pd.DataFrame([song_features(s) for s in train.lyrics]).to_pickle(CACHE / "S16_train.pkl")
pd.DataFrame([song_features(s) for s in test.lyrics]).to_pickle(CACHE / "S16_test.pkl")
print("S16", f"{time.time()-t:.0f}s", flush=True)
v = TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b\w[\w'\u2019]*\b", ngram_range=(1, 2),
                    min_df=6, max_df=0.9, binary=True, dtype=np.float32)
X = v.fit_transform(train.lyrics.map(clean)); Xt = v.transform(test.lyrics.map(clean))
print("P", X.shape, flush=True)
svm_view("P", X, Xt)
