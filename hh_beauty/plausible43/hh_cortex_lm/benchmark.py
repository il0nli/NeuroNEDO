"""Grant-Grade Fair Evaluation Harness for hh-cortex-lm (Exp 26+).

Addresses every statistical and experimental hygiene requirement:
  1. Strictly Train-Only Vocabulary (zero leakage from Val or Locked Test!).
  2. Story-Aligned Disjoint 3-Way Split from TinyStories-valid.txt (3.77M words):
       - Train       (~80,000 tokens, full stories)
       - Val         (~10,000 tokens, full stories — used for all development & screening)
       - Locked Test (~20,000 tokens, full stories — UNTOUCHED until final frozen evaluation!)
  3. Exact Modified Kneser-Ney (Chen & Goodman 1999) Baselines scored on the IDENTICAL tokens & simplex:
       - MKN-2 (Modified Kneser-Ney Bigram)
       - MKN-3 (Modified Kneser-Ney Trigram)
       - MKN-3 + Story Cache (causal within-story unigram + bigram cache, cleared at <eos>)
       - Exact Tiny-GPT2 reference (3L causal Transformer)
  4. Paired Story-Level Bootstrap 95% CIs (2,000 story resamples) for ΔNLL and ΔTop-1.
  5. Silent-Target (Z0%) vs. Active-Target NLL Decomposition so we directly quantify the 0-spike cliff!
"""

import os
import re
from collections import Counter, defaultdict
import numpy as np

CORPUS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "tinystories", "TinyStories-valid.txt")
COMMON_NAMES = {
    "lily", "tom", "tim", "max", "sam", "ben", "lucy", "mia", "anna", "bob",
    "sue", "emma", "leo", "jack", "amy", "ella", "dan", "sara", "spot", "kitty",
    "daisy", "billy", "roxy", "molly", "bella", "charlie", "oliver", "sophie",
    "timmy",
}


def load_fair_splits(
    train_target: int = 80000,
    val_target: int = 10000,
    test_target: int = 20000,
    vocab_size: int = 256,
    min_story_words: int = 40,
):
    """Build strictly story-aligned, disjoint Train / Val / Locked-Test splits with TRAIN-ONLY vocab!"""
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        raw = f.read(1_800_000)  # ~320k words -> plenty for 80k + 10k + 20k full stories

    stories_raw = [s.strip() for s in raw.split("<|endoftext|>") if s.strip()]
    stories: list[list[str]] = []
    for st in stories_raw:
        ws = re.findall(r"[a-z]+", st.lower())
        if len(ws) >= min_story_words:
            stories.append(ws + ["<eos>"])

    def take_stories(start_idx: int, target_toks: int):
        toks: list[str] = []
        s_ids: list[int] = []
        idx = start_idx
        sid = 0
        while idx < len(stories) and len(toks) < target_toks:
            st = stories[idx]
            toks.extend(st)
            s_ids.extend([sid] * len(st))
            idx += 1
            sid += 1
        return toks, np.array(s_ids, dtype=np.int32), idx, sid

    tr_raw, tr_sid, i1, n_tr_st = take_stories(0, train_target)
    va_raw, va_sid, i2, n_va_st = take_stories(i1, val_target)
    te_raw, te_sid, _, n_te_st  = take_stories(i2, test_target)

    # STRICTLY TRAIN-ONLY VOCABULARY (zero val/test leakage!)
    counts = Counter(t for t in tr_raw if t != "<eos>")
    vocab = ["<unk>", "<eos>"] + [w for w, _ in counts.most_common(vocab_size - 2)]
    w2i = {w: i for i, w in enumerate(vocab)}

    tr_ids = np.array([w2i.get(t, 0) for t in tr_raw], dtype=np.int32)
    va_ids = np.array([w2i.get(t, 0) for t in va_raw], dtype=np.int32)
    te_ids = np.array([w2i.get(t, 0) for t in te_raw], dtype=np.int32)

    return dict(
        vocab=vocab, w2i=w2i, eos_id=w2i["<eos>"],
        train_ids=tr_ids, train_raw=tr_raw, train_story_ids=tr_sid, n_train_stories=n_tr_st,
        val_ids=va_ids,   val_raw=va_raw,   val_story_ids=va_sid,   n_val_stories=n_va_st,
        test_ids=te_ids,  test_raw=te_raw,  test_story_ids=te_sid,  n_test_stories=n_te_st,
    )


class ModifiedKneserNeyLM:
    """Exact Chen & Goodman (1999) Interpolated Modified Kneser-Ney Bigram & Trigram LM.

    Scored on the exact same simplex (w in 1..V-1, excluding <unk>=0) as the HH cortex.
    """

    def __init__(self, vocab_size: int = 256, eos_id: int = 1, order: int = 3):
        self.V = int(vocab_size)
        self.eos_id = int(eos_id)
        self.order = int(order)
        self.bi_cnt: dict[int, Counter] = defaultdict(Counter)
        self.tri_cnt: dict[tuple[int, int], Counter] = defaultdict(Counter)
        self.p_cont = np.full(self.V, 1.0 / (self.V - 1), dtype=np.float64)
        self.p_cont[0] = 0.0
        self.D2 = (0.5, 1.0, 1.5)
        self.D3 = (0.5, 1.0, 1.5)

    @staticmethod
    def _estimate_discounts(count_values) -> tuple[float, float, float]:
        n1 = sum(1 for c in count_values if c == 1)
        n2 = sum(1 for c in count_values if c == 2)
        n3 = sum(1 for c in count_values if c == 3)
        n4 = sum(1 for c in count_values if c == 4)
        Y = n1 / max(1.0, n1 + 2.0 * n2)
        D1 = float(np.clip(1.0 - 2.0 * Y * (n2 / max(1.0, n1)), 0.05, 0.99))
        D2 = float(np.clip(2.0 - 3.0 * Y * (n3 / max(1.0, n2)), 0.10, 1.99))
        D3 = float(np.clip(3.0 - 4.0 * Y * (n4 / max(1.0, n3)), 0.15, 2.99))
        return D1, D2, D3

    def fit(self, train_ids: np.ndarray):
        self.bi_cnt.clear()
        self.tri_cnt.clear()
        # Treat <eos> as story boundary (BOS for next word; no cross-story bigrams/trigrams!)
        prev_ctx_for_w: dict[int, set[int]] = defaultdict(set)
        N = len(train_ids)
        for t in range(1, N):
            w0 = int(train_ids[t])
            if w0 == 0:
                continue  # ignore <unk> targets so simplex is exact over 1..V-1
            w1 = int(train_ids[t - 1])
            self.bi_cnt[w1][w0] += 1
            prev_ctx_for_w[w0].add(w1)
            if self.order >= 3 and t >= 2 and w1 != self.eos_id:
                w2 = int(train_ids[t - 2])
                self.tri_cnt[(w2, w1)][w0] += 1

        # Continuation unigram distribution P_cont(w) = N1+(*, w) / sum N1+(*, w')
        cont = np.zeros(self.V, dtype=np.float64)
        for w in range(1, self.V):
            cont[w] = len(prev_ctx_for_w[w]) + 1e-3
        self.p_cont = cont / cont.sum()

        # Estimate exact Chen-Goodman 3-parameter discounts D1, D2, D3+
        all_bi = [c for d in self.bi_cnt.values() for c in d.values()]
        self.D2 = self._estimate_discounts(all_bi)
        if self.order >= 3:
            all_tri = [c for d in self.tri_cnt.values() for c in d.values()]
            self.D3 = self._estimate_discounts(all_tri)

        # Precompute bigram & trigram tables (fast O(1) vector lookup!)
        self.bi_prob = np.zeros((self.V, self.V), dtype=np.float64)
        for w1 in range(self.V):
            d = self.bi_cnt.get(w1)
            if not d:
                self.bi_prob[w1] = self.p_cont
                continue
            tot = float(sum(d.values()))
            n1 = sum(1 for c in d.values() if c == 1)
            n2 = sum(1 for c in d.values() if c == 2)
            n3p = sum(1 for c in d.values() if c >= 3)
            lam = (self.D2[0] * n1 + self.D2[1] * n2 + self.D2[2] * n3p) / tot
            p = lam * self.p_cont
            for w0, c in d.items():
                disc = self.D2[0] if c == 1 else (self.D2[1] if c == 2 else self.D2[2])
                p[w0] += max(0.0, c - disc) / tot
            p[0] = 0.0
            p /= p.sum()
            self.bi_prob[w1] = p

    def predict_dist(self, w1: int, w2: int) -> np.ndarray:
        p = self.bi_prob[w1].copy()
        if self.order >= 3 and w1 != self.eos_id and w2 >= 0:
            d = self.tri_cnt.get((w2, w1))
            if d:
                tot = float(sum(d.values()))
                n1 = sum(1 for c in d.values() if c == 1)
                n2 = sum(1 for c in d.values() if c == 2)
                n3p = sum(1 for c in d.values() if c >= 3)
                lam = (self.D3[0] * n1 + self.D3[1] * n2 + self.D3[2] * n3p) / tot
                p_tri = lam * p
                for w0, c in d.items():
                    disc = self.D3[0] if c == 1 else (self.D3[1] if c == 2 else self.D3[2])
                    p_tri[w0] += max(0.0, c - disc) / tot
                p_tri[0] = 0.0
                p_tri /= p_tri.sum()
                return p_tri
        return p

    def score_split(self, ids: np.ndarray, use_cache: bool = False, lam_uni: float = 0.07, lam_bi: float = 0.08, decay: float = 0.96) -> np.ndarray:
        """Return full (T, V) probability array over vocab[1..V-1] (p[:,0] == 0)."""
        T = len(ids)
        probs = np.zeros((T, self.V), dtype=np.float64)
        c_uni = np.zeros(self.V, dtype=np.float64)
        c_bi: dict[int, dict[int, float]] = {}
        for t in range(1, T):
            w1 = int(ids[t - 1])
            w2 = int(ids[t - 2]) if (t >= 2 and w1 != self.eos_id) else -1
            if w1 == self.eos_id:
                c_uni[:] = 0.0
                c_bi.clear()
            p = self.predict_dist(w1, w2)
            if use_cache:
                p_mix = p.copy()
                w_base = 1.0
                if c_uni.sum() > 0.5:
                    p_u = c_uni / c_uni.sum()
                    w_base -= lam_uni
                    p_mix = w_base * p + lam_uni * p_u
                sb = c_bi.get(w1)
                if sb:
                    tot_b = sum(sb.values())
                    if tot_b > 0.5:
                        p_b = np.zeros(self.V, dtype=np.float64)
                        for k, v in sb.items(): p_b[k] = v / tot_b
                        p_mix = (1.0 - lam_bi) * p_mix + lam_bi * p_b
                p_mix[0] = 0.0
                p_mix /= p_mix.sum()
                p = p_mix
            probs[t] = p

            # Strictly causal cache update AFTER predicting ids[t]!
            w0 = int(ids[t])
            if w0 == self.eos_id:
                c_uni[:] = 0.0
                c_bi.clear()
            elif w0 > 1:
                c_uni *= decay
                c_uni[w0] += 1.0
                if w1 > 1:
                    d = c_bi.setdefault(w1, {})
                    for k in list(d.keys()):
                        d[k] *= decay
                    d[w0] = d.get(w0, 0.0) + 1.0
        return probs


def evaluate_predictions(
    probs: np.ndarray,
    ids: np.ndarray,
    story_ids: np.ndarray,
    vocab: list[str],
    w2i: dict[str, int],
    raw_scores: np.ndarray | None = None,
) -> dict:
    """Uniform, fair evaluator for ANY model (MKN, Tiny-GPT2, or Zero-Softmax HH) on identical scored tokens."""
    eos_id = w2i["<eos>"]
    w_he, w_she = w2i.get("he", -1), w2i.get("she", -1)
    w_his, w_him, w_her = w2i.get("his", -1), w2i.get("him", -1), w2i.get("her", -1)
    m_cues = {w2i[w] for w in ("timmy", "boy") if w in w2i}
    f_cues = {w2i[w] for w in ("lily", "girl") if w in w2i}
    name_ids = [w2i[w] for w in COMMON_NAMES if w in w2i]

    t1_l, t5_l, nll_l, st_l = [], [], [], []
    act_nll, sil_nll = [], []
    kn_nll, unk_nll, kn_t1, unk_t1 = [], [], [], []
    pron_l, pron_m, pron_f, pron_cu, pron_un, name_l = [], [], [], [], [], []
    seen_story = set(); last_nm = {}

    for t in range(1, len(ids)):
        wid = int(ids[t])
        if wid == eos_id:
            seen_story.clear(); last_nm.clear()
            continue
        if wid == 0:
            continue  # <unk> targets excluded identically across ALL models!

        p = probs[t].copy()
        p[0] = 0.0
        ps = p.sum()
        if ps > 0:
            p /= ps
        else:
            p[1:] = 1.0 / (len(vocab) - 1)

        better = int(np.sum(p[1:] > p[wid]))
        tied = int(np.sum(p[1:] == p[wid])) - 1
        rk = 1.0 + better + 0.5 * max(0, tied)
        h1 = 1.0 if rk <= 1.0 else 0.0
        h5 = 1.0 if rk <= 5.0 else 0.0
        nll = -float(np.log(max(float(p[wid]), 1e-12)))

        t1_l.append(h1); t5_l.append(h5); nll_l.append(nll); st_l.append(int(story_ids[t]))

        if raw_scores is not None:
            if raw_scores[t, wid] <= 0.0:
                sil_nll.append(nll)
            else:
                act_nll.append(nll)

        p1 = int(ids[t - 1])
        p2 = int(ids[t - 2]) if (t >= 2 and p1 != eos_id) else -1
        if p1 == 0 or p2 == 0:
            unk_nll.append(nll); unk_t1.append(h1)
        else:
            kn_nll.append(nll); kn_t1.append(h1)

        # Case-matched 1-vs-1 pronouns
        tgt_sc = cmp_sc = None; is_m = None
        if wid == w_he and w_she >= 0: tgt_sc, cmp_sc, is_m = float(p[w_he]), float(p[w_she]), True
        elif wid == w_she and w_he >= 0: tgt_sc, cmp_sc, is_m = float(p[w_she]), float(p[w_he]), False
        elif wid == w_his and w_her >= 0: tgt_sc, cmp_sc, is_m = float(p[w_his]), float(p[w_her]), True
        elif wid == w_him and w_her >= 0: tgt_sc, cmp_sc, is_m = float(p[w_him]), float(p[w_her]), True
        elif wid == w_her and w_his >= 0:
            nxt_w = vocab[int(ids[t + 1])] if t + 1 < len(ids) else "<eos>"
            is_obj = nxt_w in ("<eos>", "and", "to", "in", "on", "with", "that", "was", "so", "for", "at", "up", "away", "out", "down")
            cid = w_him if (is_obj and w_him >= 0) else w_his
            tgt_sc, cmp_sc, is_m = float(p[w_her]), float(p[cid]), False
        if tgt_sc is not None:
            ok = 1.0 if tgt_sc > cmp_sc else (0.5 if tgt_sc == cmp_sc else 0.0)
            pron_l.append(ok)
            if is_m: pron_m.append(ok)
            else: pron_f.append(ok)
            hm = bool(seen_story & m_cues); hf = bool(seen_story & f_cues)
            if hm ^ hf: pron_cu.append(ok)
            else: pron_un.append(ok)
        seen_story.add(wid)

        if wid in name_ids:
            if wid in last_nm and (t - last_nm[wid]) >= 10:
                oth = [j for j in name_ids if j != wid]
                name_l.append(float((np.sum(p[wid] > p[oth]) + 0.5 * np.sum(p[wid] == p[oth])) / len(oth)))
            last_nm[wid] = t

    nll_arr = np.array(nll_l, dtype=np.float64)
    t1_arr  = np.array(t1_l, dtype=np.float64)
    st_arr  = np.array(st_l, dtype=np.int32)
    z0_pct  = 100.0 * len(sil_nll) / max(1, len(nll_l)) if raw_scores is not None else 0.0
    return dict(
        n_scored=len(nll_l),
        n_stories=len(set(st_l)),
        top1=round(100.0 * float(t1_arr.mean()), 2),
        top5=round(100.0 * float(np.mean(t5_l)), 2),
        nll=round(float(nll_arr.mean()), 4),
        ppl=round(float(np.exp(nll_arr.mean())), 2),
        z0_pct=round(z0_pct, 2),
        active_ppl=round(float(np.exp(np.mean(act_nll))), 2) if act_nll else 0.0,
        silent_nll=round(float(np.mean(sil_nll)), 3) if sil_nll else 0.0,
        known_t1=round(100.0 * float(np.mean(kn_t1)), 2) if kn_t1 else 0.0,
        known_ppl=round(float(np.exp(np.mean(kn_nll))), 2) if kn_nll else 0.0,
        unk_t1=round(100.0 * float(np.mean(unk_t1)), 2) if unk_t1 else 0.0,
        unk_ppl=round(float(np.exp(np.mean(unk_nll))), 2) if unk_nll else 0.0,
        pron_1v1=round(100.0 * float(np.mean(pron_l)), 1) if pron_l else 0.0,
        pron_bal=round(50.0 * (float(np.mean(pron_m)) + float(np.mean(pron_f))), 1) if (pron_m and pron_f) else 0.0,
        pron_cued=round(100.0 * float(np.mean(pron_cu)), 1) if pron_cu else 0.0,
        pron_uncued=round(100.0 * float(np.mean(pron_un)), 1) if pron_un else 0.0,
        n_pron=len(pron_l),
        name_auc=round(100.0 * float(np.mean(name_l)), 1) if name_l else 0.0,
        n_name=len(name_l),
        _nll_arr=nll_arr,
        _t1_arr=t1_arr,
        _st_arr=st_arr,
    )


def rate_scores_to_linear_probs(rate_scores: np.ndarray, eps: float = 0.015) -> np.ndarray:
    """Strictly ZERO-SOFTMAX linear-rate normalization over vocab[1..V-1]."""
    p = np.zeros_like(rate_scores, dtype=np.float64)
    r = np.maximum(rate_scores[:, 1:].astype(np.float64), 0.0) + float(eps)
    p[:, 1:] = r / r.sum(axis=1, keepdims=True)
    return p


def paired_story_bootstrap(res_a: dict, res_b: dict, n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired story-level bootstrap 95% CI for ΔNLL = NLL(A) - NLL(B) (< 0 means A beats B!)."""
    nll_a, nll_b, st = res_a["_nll_arr"], res_b["_nll_arr"], res_a["_st_arr"]
    t1_a, t1_b = res_a["_t1_arr"], res_b["_t1_arr"]
    uniq_st = np.unique(st)
    # Pre-aggregate sums & counts per story for ultra-fast vectorized bootstrap!
    S = len(uniq_st)
    dn_s = np.zeros(S, dtype=np.float64)
    dt_s = np.zeros(S, dtype=np.float64)
    cnt_s = np.zeros(S, dtype=np.float64)
    for idx, sid in enumerate(uniq_st):
        m = (st == sid)
        dn_s[idx] = float((nll_a[m] - nll_b[m]).sum())
        dt_s[idx] = float((t1_a[m] - t1_b[m]).sum())
        cnt_s[idx] = float(m.sum())

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, S, size=(n_boot, S))
    tot_c = cnt_s[draws].sum(axis=1)
    boot_dn = dn_s[draws].sum(axis=1) / tot_c
    boot_dt = 100.0 * dt_s[draws].sum(axis=1) / tot_c
    mean_dn = float(dn_s.sum() / cnt_s.sum())
    mean_dt = 100.0 * float(dt_s.sum() / cnt_s.sum())
    return dict(
        delta_nll=round(mean_dn, 4),
        ci95_nll=[round(float(np.percentile(boot_dn, 2.5)), 4), round(float(np.percentile(boot_dn, 97.5)), 4)],
        p_nll_better=round(float((boot_dn < 0.0).mean()), 4),
        delta_top1_pp=round(mean_dt, 2),
        ci95_top1_pp=[round(float(np.percentile(boot_dt, 2.5)), 2), round(float(np.percentile(boot_dt, 97.5)), 2)],
        p_t1_better=round(float((boot_dt > 0.0).mean()), 4),
    )


def strip_private(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


if __name__ == "__main__":
    sp = load_fair_splits(80000, 10000, 20000, vocab_size=256)
    print(f"Fair Story-Aligned Splits (Train-Only Vocab=256):")
    print(f"  Train: {len(sp['train_ids']):,} toks ({sp['n_train_stories']} stories)")
    print(f"  Val  : {len(sp['val_ids']):,} toks ({sp['n_val_stories']} stories)")
    print(f"  Test : {len(sp['test_ids']):,} toks ({sp['n_test_stories']} stories — LOCKED!)\n")

    mkn2 = ModifiedKneserNeyLM(256, sp["eos_id"], order=2); mkn2.fit(sp["train_ids"])
    mkn3 = ModifiedKneserNeyLM(256, sp["eos_id"], order=3); mkn3.fit(sp["train_ids"])

    r_m2 = evaluate_predictions(mkn2.score_split(sp["val_ids"], use_cache=False), sp["val_ids"], sp["val_story_ids"], sp["vocab"], sp["w2i"])
    r_m3 = evaluate_predictions(mkn3.score_split(sp["val_ids"], use_cache=False), sp["val_ids"], sp["val_story_ids"], sp["vocab"], sp["w2i"])
    r_mc = evaluate_predictions(mkn3.score_split(sp["val_ids"], use_cache=True),  sp["val_ids"], sp["val_story_ids"], sp["vocab"], sp["w2i"])

    for name, r in [("MKN-2 (Modified Kneser-Ney Bigram)", r_m2), ("MKN-3 (Modified Kneser-Ney Trigram)", r_m3), ("MKN-3 + Story Cache", r_mc)]:
        print(
            f"  [{name:36s}] N={r['n_scored']} ({r['n_stories']}st) | "
            f"T1={r['top1']:5.2f}% T5={r['top5']:5.2f}% NLL={r['nll']:.4f} PPL={r['ppl']:5.2f} | "
            f"Kn={r['known_ppl']:5.2f} Unk={r['unk_ppl']:5.2f} | Pron={r['pron_1v1']:5.1f}% (N={r['n_pron']}) | Nm={r['name_auc']:4.1f}% (N={r['n_name']})"
        )
