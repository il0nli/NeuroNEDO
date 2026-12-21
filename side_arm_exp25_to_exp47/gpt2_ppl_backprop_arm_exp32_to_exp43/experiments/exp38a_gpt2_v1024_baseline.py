"""Exp 38a (Benchmark Yardstick — Isolated, Reversible):
Train matched Causal GPT-2 Transformers (Small 4L-256d ~3.5M params & Medium 6L-384d ~11M params)
in MLX on the EXACT SAME V = 1,024 2.5M -> 20k TinyStories split as Exp 37 so we have an honest,
exact GPT-2 PPL target to beat with our continuous dt = 0.10 ms HH cortex!
"""
import json
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from hh_cortex_lm.benchmark import evaluate_predictions, paired_story_bootstrap, strip_private
from experiments.exp37_scale_v1024_prose import load_scaled_splits


class CausalGPT2Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiHeadAttention(d_model, n_heads, bias=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)

    def __call__(self, x, mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, mask=mask)
        h2 = self.ln2(x)
        x = x + self.fc2(nn.gelu(self.fc1(h2)))
        return x


class CausalGPT2(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, ctx_len: int = 128):
        super().__init__()
        self.ctx_len = ctx_len
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(ctx_len, d_model)
        self.blocks = [CausalGPT2Block(d_model, n_heads) for _ in range(n_layers)]
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def __call__(self, idx):
        B, T = idx.shape
        pos = mx.arange(T)[None, :]
        x = self.wte(idx) + self.wpe(pos)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T).astype(x.dtype)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.ln_f(x))


def score_gpt2_stories(model: CausalGPT2, va_ids: np.ndarray, V: int, ctx_len: int = 128) -> np.ndarray:
    """Strictly causal story-aligned scoring (resets at <eos> == 1, excludes <unk>=0 on same simplex)."""
    T = len(va_ids)
    probs = np.zeros((T, V), dtype=np.float32)
    eos_pos = np.nonzero(va_ids == 1)[0]
    starts = np.concatenate([[0], eos_pos[:-1] + 1])
    ends = np.concatenate([eos_pos + 1, [T]]) if eos_pos[-1] < T - 1 else (eos_pos + 1)

    for a, b in zip(starts, ends):
        st = va_ids[a:b]
        L = len(st)
        if L <= 1:
            continue
        # Sliding causal window over story if L > ctx_len
        for pos in range(0, L - 1, ctx_len):
            end_in = min(L - 1, pos + ctx_len)
            start_in = max(0, end_in - ctx_len)
            x = mx.array(st[start_in:end_in][None, :], dtype=mx.int32)
            logits = model(x)[0]  # [win, V]
            logits = logits.at[:, 0].add(-1e9)  # exclude <unk> = 0 on identical simplex!
            p_win = mx.softmax(logits, axis=-1)
            mx.eval(p_win)
            p_np = np.array(p_win, dtype=np.float32)
            p_np[:, 0] = 0.0
            # Fill positions [pos .. end_in-1] predicting targets [pos+1 .. end_in]
            off = pos - start_in
            probs[a + pos + 1 : a + end_in + 1] = p_np[off:]
    return probs


def train_and_eval_gpt2(name: str, d_model: int, n_layers: int, n_heads: int, tr_ids, va_ids, va_sid, vocab, w2i, n_epochs: int = 6, batch_size: int = 32, ctx_len: int = 128, lr_peak: float = 1.5e-3):
    t0 = time.perf_counter()
    V = len(vocab)
    mx.random.seed(42)
    model = CausalGPT2(V, d_model, n_layers, n_heads, ctx_len=ctx_len)
    mx.eval(model.parameters())
    n_params = sum(x.size for _, x in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters()))

    # Build contiguous chunks of length ctx_len + 1 from tr_ids
    n_chunks = (len(tr_ids) - 1) // ctx_len
    arr = tr_ids[: n_chunks * ctx_len + 1]
    X_all = np.lib.stride_tricks.as_strided(
        arr, shape=(n_chunks, ctx_len), strides=(ctx_len * arr.strides[0], arr.strides[0])
    ).copy()
    Y_all = np.lib.stride_tricks.as_strided(
        arr[1:], shape=(n_chunks, ctx_len), strides=(ctx_len * arr.strides[0], arr.strides[0])
    ).copy()

    steps_per_ep = n_chunks // batch_size
    total_steps = steps_per_ep * n_epochs
    warmup_steps = max(50, int(0.05 * total_steps))
    lr_sched = optim.join_schedules(
        [optim.linear_schedule(1e-5, lr_peak, warmup_steps), optim.cosine_decay(lr_peak, max(1, total_steps - warmup_steps), end=lr_peak * 0.05)],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.02)

    def loss_fn(m, x, y):
        logits = m(x)  # [B, T, V]
        mask = (y > 0).astype(mx.float32)
        logits_m = logits.at[:, :, 0].add(-1e9)
        ce = nn.losses.cross_entropy(logits_m, y, reduction="none") * mask
        return mx.sum(ce) / mx.maximum(mx.sum(mask), 1.0)

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    rng = np.random.default_rng(42)
    best_r = None
    for ep in range(n_epochs):
        perm = rng.permutation(n_chunks)
        for i0 in range(0, n_chunks - batch_size + 1, batch_size):
            b_idx = perm[i0 : i0 + batch_size]
            xb = mx.array(X_all[b_idx], dtype=mx.int32)
            yb = mx.array(Y_all[b_idx], dtype=mx.int32)
            loss, grads = loss_and_grad(model, xb, yb)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
        probs_va = score_gpt2_stories(model, va_ids, V, ctx_len=ctx_len)
        r_va = evaluate_predictions(probs_va, va_ids, va_sid, vocab, w2i)
        if best_r is None or r_va["ppl"] < best_r["ppl"]:
            best_r = r_va
        print(
            f"  [{name:18s} ep={ep+1}/{n_epochs} ({n_params/1e6:.2f}M params, {time.perf_counter()-t0:5.1f}s)] "
            f"T1={r_va['top1']:5.2f}% T5={r_va['top5']:5.2f}% PPL={r_va['ppl']:5.2f} | Pron={r_va['pron_1v1']:5.1f}% Name={r_va['name_auc']:4.1f}%",
            flush=True,
        )
    return best_r, n_params, time.perf_counter() - t0


def main():
    sp = load_scaled_splits(2500000, 20000, vocab_size=1024)
    tr_ids, va_ids = sp["train_ids"], sp["val_ids"]
    va_sid, vocab, w2i = sp["val_story_ids"], sp["vocab"], sp["w2i"]
    print("=" * 145)
    print("EXP 38a: PROPER CONVERGED GPT-2 BENCHMARK ON IDENTICAL V=1024 2.5M -> 20k SPLIT (COSINE LR, 6 EPOCHS)")
    print("=" * 145)

    r_tiny, p1, t1 = train_and_eval_gpt2("GPT2-4L-256d", 256, 4, 4, tr_ids, va_ids, va_sid, vocab, w2i, n_epochs=6, batch_size=32, lr_peak=1.5e-3)
    r_med,  p2, t2 = train_and_eval_gpt2("GPT2-6L-384d", 384, 6, 6, tr_ids, va_ids, va_sid, vocab, w2i, n_epochs=5, batch_size=32, lr_peak=1.2e-3)

    out = {
        "gpt2_4L_256d_best": {"params": p1, "time_s": round(t1, 1), "metrics": strip_private(r_tiny)},
        "gpt2_6L_384d_best": {"params": p2, "time_s": round(t2, 1), "metrics": strip_private(r_med)},
    }
    with open("results/exp38a_gpt2_v1024_2500k.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved GPT-2 V=1024 benchmark -> results/exp38a_gpt2_v1024_2500k.json")


if __name__ == "__main__":
    main()
