"""Exp 49 feature layer alone over all 16,000 training words: F1 statistics every 2,048 words (stability check, R3).

"probe" presents every real vocabulary word once without learning or advancing state; "stream" is the codes the
cortex actually receives in that chunk of the training stream.

  PYTHONPATH=.:src python experiments/exp49_feature_stability.py [param=value ...]
"""
import sys, json, numpy as np
from experiments.exp01_stm_ltm_plasticity import load_tinystories
from hh_cortex_lm.embedding_codec import GloveCodec
prm = {k: float(v) for k, v in (a.split("=") for a in sys.argv[1:])}
ids, vocab, _ = load_tinystories(max_tokens=18500, vocab_size=256); tr = np.asarray(ids)[:16000]
cd = GloveCodec(vocab, tr, seed=56, **prm)
order = 2 + np.random.default_rng(0).permutation(254)
zz = cd.z[order]; zn = zz / np.linalg.norm(zz, axis=1, keepdims=True); cos = zn @ zn.T; iu = np.triu_indices(254, 1)
for i in range(0, 16000, 256):
    _, codes = cd.encode(tr[i:i + 256], do_learn=True)
    if (i + 256) % 2048 == 0 or i + 256 >= 16000:
        cnt2, _ = cd.feature.run(cd.a_in[np.concatenate([order, order])], learn=False, keep_state=False)
        A, B = cnt2[:254] > 0, cnt2[254:] > 0; n = A.sum(1)
        inter = A.astype(float) @ A.T.astype(float); un = n[:, None] + n[None, :] - inter
        jac = np.where(un > 0, inter / np.maximum(un, 1), 0)[iu]; m = ((n[:, None] > 0) & (n[None, :] > 0))[iu]
        r = np.corrcoef(jac[m], cos[iu][m])[0, 1] if m.sum() > 2 else float("nan")
        selfj = ((A & B).sum(1) / np.maximum((A | B).sum(1), 1))[(A | B).any(1)].mean()
        stream_act = (codes[:, 2:] > 0).sum(1)[np.asarray(tr[i:i + 256]) > 1]
        print(f"{i+256:6d} words | probe: active {n.mean():5.1f} (max {n.max():3d}) silent {100*(n==0).mean():4.1f}% ovl {jac[m].mean():.3f} r {r:+.3f} self {selfj:.3f} used {int(A.any(0).sum())} | "
              f"stream chunk active mean {stream_act.mean():5.1f} max {stream_act.max():3d} | bias [{cd.feature.bias.min():+.2f}, {cd.feature.bias.max():+.2f}] mean {cd.feature.bias.mean():+.2f}", flush=True)
