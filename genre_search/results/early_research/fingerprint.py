import re
import numpy as np
TAG_RE = re.compile(r"\[[^\]]*\]")
SECTIONS = ["verse", "chorus", "hook", "bridge", "intro", "outro", "pre-chorus", "refrain", "interlude", "produced"]
CHARS = {"curly_apos": "\u2019", "straight_apos": "'", "curly_quote": "\u201c", "straight_quote": '"', "ellipsis": "\u2026",
         "em_dash": "\u2014", "hyphen": "-", "semicolon": ";", "colon": ":", "period": ".", "comma": ",", "excl": "!",
         "quest": "?", "paren": "(", "star": "*", "amp": "&", "nbsp": "\xa0", "em4_space": "\u2005",
         "math_space": "\u205f", "zw_space": "\u200b", "cyr_e": "\u0435"}

def fingerprint(s):
    lines = s.split("\n")
    nonempty = [l for l in lines if l.strip()]
    lyric_lines = [l for l in nonempty if not l.lstrip().startswith("[")]
    tags = [t.lower() for t in re.findall(r"\[([^\]]*)\]", s)]
    body = TAG_RE.sub(" ", s)
    words = re.findall(r"[\w']+", body.lower())
    nw, nl, nc, nll = max(len(words), 1), max(len(nonempty), 1), max(len(s), 1), max(len(lyric_lines), 1)
    lens = [len(l) for l in lyric_lines] or [0]
    f = {
        # 1. size & shape
        "log_chars": np.log1p(len(s)), "log_words": np.log1p(len(words)), "log_lines": np.log1p(len(nonempty)),
        "words_per_line": len(words) / nl, "empty_line_frac": 1 - len(nonempty) / max(len(lines), 1),
        "line_len_mean": np.mean(lens), "line_len_std": np.std(lens), "line_len_max": max(lens),
        "stanzas": len(re.split(r"\n\s*\n", s.strip())),
        # 2. repetition
        "ttr": len(set(words)) / nw,
        "unique_line_frac": len({l.strip().lower() for l in lyric_lines}) / nll,
        "repeat_marks": len(re.findall(r"\(?x\d\)?|\brepeat\b", s, flags=re.I)),
        # 3. section tags
        "n_tags": len(tags), "tag_with_colon": sum(":" in t for t in tags),
        # 4. typing habits
        "avg_word_len": sum(map(len, words)) / nw,
        "upper_frac": sum(ch.isupper() for ch in body) / nc,
        "punct_frac": sum(ch in ".,;:!?" for ch in body) / nc,
        "paren_per_line": body.count("(") / nl,
        "digit_frac": sum(ch.isdigit() for ch in body) / nc,
        "nonascii_frac": sum(ord(ch) > 127 for ch in body) / nc,
        "in_apos_frac": sum(w.endswith("in'") for w in words) / nw,
        "speaker_lines": len(re.findall(r"^[A-Z][A-Z .'-]{1,25}:", s, flags=re.M)) / nl,
        "line_upper_start": sum(l.lstrip()[0].isupper() for l in lyric_lines) / nll,
        "line_end_punct": sum(l.rstrip()[-1] in ".,!?;:" for l in lyric_lines) / nll,
        "line_all_caps": sum(l.isupper() for l in lyric_lines) / nll,
    }
    f.update({"tag_" + k: sum(k in t for t in tags) for k in SECTIONS})
    f.update({k: s.count(c) / nc * 1000 for k, c in CHARS.items()})
    return f
