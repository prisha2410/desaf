#!/usr/bin/env python3
"""
A sixth cue on PAN itself: is MEANING similarity reversed at Hard author changes too, and is it more than shared
words?

Cue: embed_dissim = 1 - cosine of the two sentences' embeddings (all-MiniLM-L6-v2 by default, embed_utils.py).
AUC = P(change boundary more dissimilar than a no-change boundary): > 0.5 normal, < 0.5 reversed. 95% CIs resample
whole documents. Per tier and split:
  unmatched        embed_dissim AUC over all boundaries
  content-matched  the same AUC, comparing changes only with no-change boundaries at the same content overlap
                   (bin 0 = no shared content word, then --bins quantile bins of positive overlap; content overlap =
                   TF-IDF cosine without stop words, fitted on the train split, as in pan_direction_followup.py).
                   If this stays < 0.5, the meaning similarity at Hard changes goes beyond shared words.
  lag 1 / 2 / 3    embed_dissim between the sentence after the boundary and the sentence 1, 2 or 3 back, on
                   boundaries whose two previous boundaries are same-author (same rule as pan_extra_checks.py)
Also printed for reference: the content-overlap AUC computed here (should be close to the paper's).

PRE-REGISTERED PREDICTION (written 2026-11-26, before any run; commit this before running):
  P1 PAN 2025 Hard validation: unmatched embed_dissim AUC <= 0.40 (reversed, like content overlap 0.277).
  P2 PAN 2025 Hard validation: content-matched AUC < 0.47 (meaning similarity is reversed beyond shared words).
  P3 PAN 2025 Hard validation: lag-1 AUC < lag-2 AUC, and lag-2 and lag-3 within 0.05 of chance (the similarity
     sits at the join, as for content overlap).
  P4 PAN 2025 Easy validation: unmatched AUC >= 0.60 (normal direction).
  P5 The Hard test split gives the same signs as validation for P1 and P2.
Report all five whatever the outcome.

Run from the repository root (pip install sentence-transformers first; GPU used if present, CPU also works):
    python scripts/embedding_clue_pan.py --data-root data/raw/pan2025_full --name pan2025
Optional, the 2026 edition (not reversed on the word cues):
    python scripts/embedding_clue_pan.py --data-root "D:\\mawsa26-pan-zenodo" --name pan2026
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pan_direction_followup import load_split, auc_fast, grouped_auc, doc_index, boot_ci, tag, ci_txt, clean, \
    quantile_bins  # noqa: E402
from embed_utils import encode, DEFAULT_MODEL  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--splits", default="validation,test")
    p.add_argument("--tiers", default="easy,medium,hard")
    p.add_argument("--tfidf-split", default="train")
    p.add_argument("--embed-model", default=DEFAULT_MODEL)
    p.add_argument("--embed-cache", default="results/embeddings")
    p.add_argument("--bins", type=int, default=10)
    p.add_argument("--boot", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="results/embedding_clue")
    return p.parse_args()


def main():
    a = parse_args()
    rng = np.random.RandomState(a.seed)
    tiers = [t.strip() for t in a.tiers.split(",") if t.strip()]
    splits = [s.strip() for s in a.splits.split(",") if s.strip()]
    from sklearn.feature_extraction.text import TfidfVectorizer
    fit = [s for t in tiers for sents, _ in load_split(a.data_root, t, a.tfidf_split) for s in sents]
    vec = TfidfVectorizer(max_features=50000, stop_words="english").fit(fit)

    data = {(t, sp): load_split(a.data_root, t, sp) for sp in splits for t in tiers}
    all_sents = sorted({s for docs in data.values() for sents, _ in docs for s in sents})
    E = encode(all_sents, a.embed_model, a.embed_cache)
    row = {s: i for i, s in enumerate(all_sents)}

    out = {"name": a.name, "model": a.embed_model, "results": {}}
    print("=" * 110)
    print(f"{a.name}: embedding dissimilarity at author changes (AUC; N > 0.5 normal, R < 0.5 reversed)")
    print("=" * 110)
    print(f"{'tier/split':20s}{'n changes':>10s}{'content ovl':>14s}{'embed':>14s}{'embed | ovl':>14s}"
          f"{'lag 1':>10s}{'lag 2':>10s}{'lag 3':>10s}")
    for (t, sp), docs in data.items():
        y, doc, ovl, ed = [], [], [], []
        ly, ldoc, lag = [], [], [[], [], []]
        for di, (sents, lab) in enumerate(docs):
            idx = np.array([row[s] for s in sents])
            X = vec.transform(sents)
            o = np.asarray(X[:-1].multiply(X[1:]).sum(axis=1)).ravel()
            cos = np.einsum("ij,ij->i", E[idx[:-1]], E[idx[1:]])
            y += list(lab); doc += [di] * len(lab); ovl += list(o); ed += list(1.0 - cos)
            for i in range(2, len(lab)):
                if lab[i - 1] != 0 or lab[i - 2] != 0:
                    continue
                ly.append(lab[i]); ldoc.append(di)
                for k, prev in enumerate((i, i - 1, i - 2)):
                    lag[k].append(1.0 - float(E[idx[i + 1]] @ E[idx[prev]]))
        y, doc, ovl, ed = np.array(y), np.array(doc), np.array(ovl), np.array(ed)
        g = quantile_bins(ovl, a.bins, zero_bin=True)
        stat = lambda i, cid: np.array([auc_fast(-ovl[i], y[i]), auc_fast(ed[i], y[i]),
                                        grouped_auc(ed[i], y[i], g[i])])
        main_auc = stat(np.arange(len(y)), None)
        lo, hi = boot_ci(stat, doc_index(doc), a.boot, rng)
        ly, ldoc, L = np.array(ly), np.array(ldoc), np.array(lag).T
        if len(ly) and ly.sum() > 0 and (ly == 0).sum() > 0:
            lstat = lambda i, cid: np.array([auc_fast(L[i, k], ly[i]) for k in range(3)])
            lag_auc = lstat(np.arange(len(ly)), None)
            llo, lhi = boot_ci(lstat, doc_index(ldoc), a.boot, rng)
        else:
            lag_auc = llo = lhi = np.full(3, np.nan)
        key = f"{t}/{sp}"
        print(f"{key:20s}{int(y.sum()):>10d}" + "".join(f"{tag(x):>14s}" for x in main_auc)
              + "".join(f"{tag(x):>10s}" for x in lag_auc))
        print(f"{'':30s}" + "".join(f"{ci_txt(l, h):>14s}" for l, h in zip(lo, hi))
              + "".join(f"{ci_txt(l, h):>10s}" for l, h in zip(llo, lhi)))
        names = ["content_overlap", "embed_dissim", "embed_dissim_content_matched"]
        out["results"][key] = {
            "n_boundaries": int(len(y)), "n_changes": int(y.sum()),
            "mean_cos_change": float(1 - ed[y == 1].mean()), "mean_cos_same": float(1 - ed[y == 0].mean()),
            "auc": {n: {"auc": float(x), "ci": [float(l), float(h)]} for n, x, l, h in zip(names, main_auc, lo, hi)},
            "lag": {f"lag{k + 1}": {"auc": float(x), "ci": [float(l), float(h)]}
                    for k, (x, l, h) in enumerate(zip(lag_auc, llo, lhi))},
            "lag_n": int(len(ly))}
    print("\ncontent ovl = content-overlap AUC (P(change shares LESS)); embed | ovl = embed AUC at matched overlap")
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{a.name}.json").write_text(json.dumps(clean(out), indent=1), encoding="utf-8")
    print(f"Saved {od / (a.name + '.json')}")


if __name__ == "__main__":
    main()
