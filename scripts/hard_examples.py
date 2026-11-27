#!/usr/bin/env python3
"""
Real examples for the slide on PAN 2025 Hard: author changes that look MORE alike than same-author pairs.

Model-free, CPU, about a minute. Reads one tier/split, scores every boundary with the same two clues the slide
talks about, and writes a Markdown file of candidate examples to choose from by hand:

  content overlap      TF-IDF cosine of content words (English stop words removed), fitted on the train split,
                       as in pan_direction_followup.py (the vectorizer is refitted here, so values can differ
                       slightly from the paper's; the AUC printed at the top is a sanity check, not a new number)
  |log length ratio|   |log((words_a + 1) / (words_b + 1))|

Three sections:
  1. Base rates to put on the slide NEXT TO the example, so the example is not read as cherry-picked:
     share of changes vs same-author boundaries that share at least one content word, and median length gap.
  2. Same-document pairs: in one document, an author change whose two sentences share content words and have
     similar length, next to a same-author boundary that shares no content word and differs a lot in length.
     This is the slide example: one document, two boundaries, the "wrong" one looks more alike.
  3. The look-alike changes alone, ranked, with their percentile among all changes (be honest about how
     typical the chosen one is: a change at the 70th-90th percentile is a fairer example than the top one).

Filters (all optional): skip sentences repeated >= 10 times in the split (bot lines, subreddit rules), sentences
outside --min-words..--max-words, sentences with URLs, and sentences with words from a short profanity list.
Read every candidate yourself before putting it on a slide: these are real Reddit sentences.

Run from the repository root:
    python scripts/hard_examples.py --data-root data/raw/pan2025_full --tier hard --split test
"""
import argparse
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pan_direction_followup import load_split, auc_fast  # noqa: E402

URL = re.compile(r"https?://|www\.|\.com\b|/r/|/u/", re.I)
ROUGH = re.compile(r"\b(fuck\w*|shit\w*|bitch\w*|cunt\w*|dick\w*|cock\w*|pussy|nigg\w*|fag\w*|retard\w*|"
                   r"whore\w*|slut\w*|rape\w*|porn\w*)\b", re.I)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--tier", default="hard")
    p.add_argument("--split", default="test")
    p.add_argument("--tfidf-split", default="train", help="split (all tiers) that fits the content TF-IDF")
    p.add_argument("--min-words", type=int, default=8)
    p.add_argument("--max-words", type=int, default=35)
    p.add_argument("--max-loglen", type=float, default=0.25, help="look-alike change: |log length ratio| at most")
    p.add_argument("--min-shared", type=int, default=2, help="look-alike change: shared content words at least")
    p.add_argument("--min-loglen-contrast", type=float, default=0.5,
                   help="contrast same-author pair: |log length ratio| at least (0.5 = about 1.65x longer)")
    p.add_argument("--keep-rough", action="store_true", help="do not drop sentences with profanity")
    p.add_argument("--n", type=int, default=15, help="candidates per section")
    p.add_argument("--pct-lo", type=float, default=0.0,
                   help="keep look-alike changes whose overlap is at or above this percentile among all changes")
    p.add_argument("--pct-hi", type=float, default=100.0, help="... and at or below this percentile")
    p.add_argument("--out", default="results/slide_examples/hard_examples.md")
    return p.parse_args()


def main():
    a = parse_args()
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = load_split(a.data_root, a.tier, a.split)
    fit_sents = [s for t in ("easy", "medium", "hard") for doc_sents, _ in load_split(a.data_root, t, a.tfidf_split)
                 for s in doc_sents]
    vec = TfidfVectorizer(max_features=50000, stop_words="english").fit(fit_sents)
    analyze = vec.build_analyzer()
    freq = Counter(s for sents, _ in docs for s in sents)

    rows = []  # one per boundary
    for d, (sents, ch) in enumerate(docs):
        X = vec.transform(sents)
        ovl = np.asarray(X[:-1].multiply(X[1:]).sum(axis=1)).ravel()
        toks = [set(analyze(s)) for s in sents]
        words = [len(s.split()) for s in sents]
        for i, lab in enumerate(ch):
            sa, sb = sents[i], sents[i + 1]
            ok = all(a.min_words <= len(s.split()) <= a.max_words and freq[s] < 10 and not URL.search(s)
                     and (a.keep_rough or not ROUGH.search(s)) for s in (sa, sb))
            rows.append({"doc": d, "i": i, "y": lab, "ovl": float(ovl[i]),
                         "loglen": abs(math.log((words[i] + 1) / (words[i + 1] + 1))),
                         "shared": sorted(toks[i] & toks[i + 1]), "ok": ok})

    y = np.array([r["y"] for r in rows])
    ovl = np.array([r["ovl"] for r in rows])
    ll = np.array([r["loglen"] for r in rows])
    has = np.array([len(r["shared"]) > 0 for r in rows])
    auc_ovl = auc_fast(-ovl, y)
    auc_len = auc_fast(ll, y)
    chg_ovl_sorted = np.sort(ovl[y == 1])

    def pct(v):  # percentile of a change's overlap among all changes
        return 100.0 * np.searchsorted(chg_ovl_sorted, v, side="right") / len(chg_ovl_sorted)

    out = []
    w = out.append
    w(f"# PAN 2025 {a.tier} ({a.split}): author changes that look alike\n")
    w(f"{len(docs)} documents, {len(y)} boundaries, {int(y.sum())} author changes.\n")
    if a.pct_lo > 0 or a.pct_hi < 100:
        w(f"Look-alike changes limited to the {a.pct_lo:.0f}th-{a.pct_hi:.0f}th percentile of overlap among all "
          "changes.\n")
    w("## 1. Base rates (put one of these on the slide next to the example)\n")
    w("| | Author change | Same author |")
    w("|---|---|---|")
    w(f"| share at least one content word | {has[y == 1].mean():.0%} | {has[y == 0].mean():.0%} |")
    w(f"| mean content overlap (TF-IDF cosine) | {ovl[y == 1].mean():.3f} | {ovl[y == 0].mean():.3f} |")
    w(f"| median length ratio (longer / shorter) | {math.exp(np.median(ll[y == 1])):.2f}x "
      f"| {math.exp(np.median(ll[y == 0])):.2f}x |")
    w(f"\nSanity check against the paper: content-overlap AUC {auc_ovl:.3f}, |log length ratio| AUC {auc_len:.3f} "
      "(below 0.5 = changes look more alike). For Hard test the paper reports 0.283 for content overlap; "
      "small differences come from refitting the TF-IDF here.\n")

    def show(r, label):
        sents = docs[r["doc"]][0]
        i = r["i"]
        before = sents[i - 1] if i > 0 else None
        after = sents[i + 2] if i + 2 < len(sents) else None
        lines = [f"**{label}** (doc {r['doc']}, boundary {i}; overlap {r['ovl']:.3f}, "
                 f"length {len(sents[i].split())} vs {len(sents[i + 1].split())} words, "
                 f"shared content words: {', '.join(r['shared']) or 'none'})", ""]
        if before:
            lines.append(f"> _(context)_ {before}")
        lines.append(f"> **A:** {sents[i]}")
        lines.append(f"> {'— AUTHOR CHANGES —' if r['y'] else '— same author —'}")
        lines.append(f"> **B:** {sents[i + 1]}")
        if after:
            lines.append(f"> _(context)_ {after}")
        lines.append("")
        return lines

    def lookalike(r):
        return (r["y"] == 1 and r["ok"] and len(r["shared"]) >= a.min_shared and r["loglen"] <= a.max_loglen
                and a.pct_lo <= pct(r["ovl"]) <= a.pct_hi)

    def contrast(r):
        return r["y"] == 0 and r["ok"] and not r["shared"] and r["loglen"] >= a.min_loglen_contrast

    by_doc = {}
    for r in rows:
        by_doc.setdefault(r["doc"], []).append(r)
    pairs = []
    for d, rs in by_doc.items():
        cs = [r for r in rs if lookalike(r)]
        ss = [r for r in rs if contrast(r)]
        if cs and ss:
            c = max(cs, key=lambda r: (len(r["shared"]), r["ovl"]))
            s = max(ss, key=lambda r: r["loglen"])
            pairs.append((c, s))
    pairs.sort(key=lambda p: (-len(p[0]["shared"]), p[0]["loglen"]))

    w(f"## 2. Same-document pairs ({len(pairs)} documents qualify; first {min(a.n, len(pairs))} shown)\n")
    w("In each document below, the author change shares content words and has similar length, while a "
      "same-author boundary shares no content word and differs a lot in length.\n")
    for k, (c, s) in enumerate(pairs[:a.n], 1):
        w(f"### Pair {k} (change at the {pct(c['ovl']):.0f}th percentile of overlap among all changes)\n")
        out.extend(show(c, "Author change"))
        out.extend(show(s, "Same author"))

    singles = sorted([r for r in rows if lookalike(r)], key=lambda r: (-len(r["shared"]), r["loglen"]))
    w(f"## 3. Look-alike author changes on their own ({len(singles)} qualify; first {min(a.n, len(singles))} "
      "shown)\n")
    for r in singles[:a.n]:
        out.extend(show(r, f"Author change, {pct(r['ovl']):.0f}th percentile of overlap among changes"))

    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[:12]))
    print(f"\n{len(pairs)} same-document pairs, {len(singles)} look-alike changes. Wrote {path}")


if __name__ == "__main__":
    main()
