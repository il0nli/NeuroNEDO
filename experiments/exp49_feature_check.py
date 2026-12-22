"""Exp 49 check F1 (pre-registered in docs/EVIDENCE.md): the feature layer after 2,000 training words.

Trains the feature layer alone on the first 2,000 training words, then presents every real vocabulary word once
(without learning or advancing its state) and reports the F1 criteria plus same-word reliability.

  PYTHONPATH=.:src python experiments/exp49_feature_check.py [param=value ...]
"""
import sys, json, time, numpy as np
from experiments.exp01_stm_ltm_plasticity import load_tinystories
from hh_cortex_lm.embedding_codec import GloveCodec
prm = {k: float(v) for k, v in (a.split("=") for a in sys.argv[1:])}
ids, vocab, _ = load_tinystories(max_tokens=18500, vocab_size=256)
ids = np.asarray(ids); tr = ids[:16000]
t0 = time.time()
cd = GloveCodec(vocab, tr, seed=7 + 49, **prm)
for i in range(0, 2000, 256):
    cd.encode(tr[i:min(i + 256, 2000)], do_learn=True)
t_tr = time.time() - t0
order = 2 + np.random.default_rng(0).permutation(254)
cnt, drv = cd.feature.run(cd.a_in[order], learn=False, keep_state=False)
act = cnt > 0
n_act = act.sum(1)
inter = act.astype(float) @ act.T.astype(float)
union = n_act[:, None] + n_act[None, :] - inter
jac = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
iu = np.triu_indices(len(order), 1)
zz = cd.z[order]; zn = zz / np.linalg.norm(zz, axis=1, keepdims=True); cos = zn @ zn.T
live = (n_act[:, None] > 0) & (n_act[None, :] > 0)
m = live[iu]
r = float(np.corrcoef(jac[iu][m], cos[iu][m])[0, 1]) if m.sum() > 2 else float("nan")
res = dict(mean_active=float(n_act.mean()), silent_pct=100 * float((n_act == 0).mean()),
           mean_overlap=float(jac[iu][m].mean()), overlap_glove_r=r, cells_used=int(act.any(0).sum()),
           spikes_per_word=float(cnt.sum(1).mean()), stream_silent_pct=100 * cd.n_silent / max(1, cd.n_real),
           bias_range=[float(cd.feature.bias.min()), float(cd.feature.bias.max())], drive_range=[float(drv.min()), float(drv.max())],
           train_s=round(t_tr, 1))
ok = dict(active_2_20=2 <= res["mean_active"] <= 20, silent_lt5=res["silent_pct"] < 5, overlap_lt05=res["mean_overlap"] < 0.5,
          corr_pos=res["overlap_glove_r"] > 0, half_cells=res["cells_used"] >= 127)
cnt2, _ = cd.feature.run(cd.a_in[np.concatenate([order, order])], learn=False, keep_state=False)
A, B = cnt2[:254] > 0, cnt2[254:] > 0
res["self_overlap"] = float(((A & B).sum(1) / np.maximum((A | B).sum(1), 1))[(A | B).any(1)].mean())
print(json.dumps(dict(params=prm, **res), indent=None))
print("F1", "PASS" if all(ok.values()) else "FAIL", ok)
