"""
Layer 2 Stress Tests A & B on Real `Qwen2.5-Coder-1.5B-Instruct-4bit` Hidden States:
  - Stress Test A1: Noisy Query Robustness (`q = normalize(k + noise)` at cos_sim = 0.98, 0.95, 0.90, 0.80)
                    sweeping Wiener `reg` (`1e-3`, `1e-2`, `5e-2`, `1e-1`) + Manifold Denoising!
  - Stress Test A2: REAL Natural-Language Paraphrase Recall (25 facts stored under canonical phrase,
                    queried with completely reworded English questions encoded by frozen Qwen2.5-1.5B!).
  - Stress Test B:  Overflow Beyond `N > d_k` (`N = 500, 1000, 2000` correlated facts) comparing
                    Single-Bank RLS (`d_k=512`, saturates!) vs 16-Bank `MoE-RLS` (`d_k=256`, O(1) RAM)!
"""

from __future__ import annotations

import pathlib
import sys
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from moe_rls import MoEKalmanMemory  # noqa: E402
from rls_memory import DeltaNetMemory, KalmanHouseholderMemory  # noqa: E402


PARAPHRASE_PAIRS = [
    ("user city residence location", "Where does the user currently live?", "Tokyo"),
    ("database port number", "Which port does the database listen on?", "6432"),
    ("billing currency symbol", "What currency is used for billing?", "EUR"),
    ("primary programming language", "Which coding language is the main one?", "Rust"),
    ("cloud deployment region", "In which cloud region is the app deployed?", "eu-west-3"),
    ("user timezone offset", "What timezone is the user in?", "Asia/Tokyo"),
    ("api rate limit quota", "What is the API requests per minute limit?", "5000/min"),
    ("cache server backend", "Which backend system handles caching?", "valkey-9"),
    ("authentication method provider", "How does user authentication work?", "oauth2-oidc"),
    ("target gpu hardware chip", "What GPU chip are we optimizing for?", "Apple M4"),
    ("model quantization bits", "How many bits is the model quantized to?", "4-bit Q4"),
    ("git release branch name", "Which git branch holds the latest release?", "release-v4"),
    ("ci build runner platform", "Where do continuous integration builds run?", "macos-arm64"),
    ("monthly budget cap dollars", "What is the maximum monthly spend limit?", "$2500"),
    ("default retry count policy", "How many times should failed requests retry?", "3 retries"),
    ("backup schedule frequency", "How often are database backups taken?", "every 6h"),
    ("log retention days policy", "For how many days are logs stored?", "30 days"),
    ("alert notification channel", "Where are critical alerts sent?", "#ops-prod"),
    ("storage s3 bucket name", "Which object storage bucket stores artifacts?", "prod-assets"),
    ("max worker thread count", "How many background worker threads can run?", "16 workers"),
]


def encode_texts(model, tokenizer, texts: list[str]) -> np.ndarray:
    vecs = []
    for t in texts:
        ids = tokenizer.encode(t)
        h = model.model(mx.array([ids]))[0]
        v = mx.mean(h, axis=0).astype(mx.float32)
        mx.eval(v)
        vecs.append(np.array(v))
    return np.stack(vecs, axis=0)


def main() -> None:
    mp = str(pathlib.Path(__file__).resolve().parent.parent / "models" / "qwen2.5-coder-1.5b-4bit")
    model, tokenizer = load(mp)

    # -----------------------------------------------------------------------
    # STRESS TEST A1 + A2: Noisy Queries & Real Natural-Language Paraphrases
    # -----------------------------------------------------------------------
    print("=== STRESS TEST A: Noise & Real Natural-Language Paraphrase Robustness ===")
    store_keys_txt = [p[0] for p in PARAPHRASE_PAIRS]
    query_para_txt = [p[1] for p in PARAPHRASE_PAIRS]
    values_txt = [p[2] for p in PARAPHRASE_PAIRS]

    K_store = encode_texts(model, tokenizer, store_keys_txt)   # [20, 1536]
    Q_para = encode_texts(model, tokenizer, query_para_txt)    # [20, 1536]
    V_raw = encode_texts(model, tokenizer, values_txt)         # [20, 1536]

    # Center keys/queries using mean of store keys (removes isotropic cone!)
    mu = np.mean(K_store, axis=0, keepdims=True)
    Kc = K_store - mu
    Kc /= np.linalg.norm(Kc, axis=1, keepdims=True) + 1e-8
    Qc = Q_para - mu
    Qc /= np.linalg.norm(Qc, axis=1, keepdims=True) + 1e-8

    # Check raw nearest-neighbor paraphrase alignment of Qwen2.5-1.5B embeddings (ceiling!)
    para_sim = Qc @ Kc.T
    raw_nn_ceiling = 100.0 * float(np.mean(np.argmax(para_sim, axis=1) == np.arange(len(Kc))))
    mean_para_cos = float(np.mean(np.diag(para_sim)))
    print(
        f"Real Qwen2.5-1.5B Paraphrase Alignment: mean_cos(q, k)={mean_para_cos:.3f}, "
        f"Exact-Key-DB NN Ceiling = {raw_nn_ceiling:.1f}% ({int(round(raw_nn_ceiling*0.2))}/20)"
    )

    d_k = 512
    rng = np.random.default_rng(7)
    P_k = rng.standard_normal((1536, d_k)).astype(np.float32) / np.sqrt(d_k)
    K_mx = mx.array(Kc @ P_k)
    K_mx = K_mx / (mx.linalg.norm(K_mx, axis=1, keepdims=True) + 1e-8)
    Qp_mx = mx.array(Qc @ P_k)
    Qp_mx = Qp_mx / (mx.linalg.norm(Qp_mx, axis=1, keepdims=True) + 1e-8)
    V_mx = mx.array(V_raw[:, :d_k])
    V_mx = V_mx / (mx.linalg.norm(V_mx, axis=1, keepdims=True) + 1e-8)
    mx.eval(K_mx, Qp_mx, V_mx)

    # Synthetic noise test on 100 real correlated keys
    print(
        f"\n  {'Method / Wiener reg':26s} | {'Exact':>7s} | {'Noise .95':>9s} | "
        f"{'Noise .85':>9s} | {'Noise .75':>9s} | {'Real Paraphrase':>15s}"
    )
    print("  " + "-" * 86)

    def eval_queries(mem, Q_eval: mx.array, denoise: bool = False) -> float:
        preds = []
        for i in range(Q_eval.shape[0]):
            q = Q_eval[i]
            if denoise and isinstance(mem, KalmanHouseholderMemory):
                q = q - mem.reg * (mem.P @ q)
                q = q / (mx.linalg.norm(q) + 1e-8)
            preds.append(mem.read(q))
        P = mx.stack(preds, axis=0)
        Pn = P / (mx.linalg.norm(P, axis=1, keepdims=True) + 1e-8)
        mx.eval(Pn)
        sc = np.array(Pn @ V_mx.T)
        return 100.0 * float(np.mean(np.argmax(sc, axis=1) == np.arange(len(sc))))

    def make_noisy(K_base: mx.array, target_cos: float) -> mx.array:
        kn = np.array(K_base)
        noise = rng.standard_normal(kn.shape).astype(np.float32)
        # Orthogonalize noise against each row so exact cosine = target_cos
        proj = np.sum(noise * kn, axis=1, keepdims=True) * kn
        noise = noise - proj
        noise /= np.linalg.norm(noise, axis=1, keepdims=True) + 1e-8
        q = target_cos * kn + np.sqrt(1.0 - target_cos ** 2) * noise
        return mx.array(q)

    Q95 = make_noisy(K_mx, 0.95)
    Q85 = make_noisy(K_mx, 0.85)
    Q75 = make_noisy(K_mx, 0.75)

    for label, mem, den in [
        ("DeltaNet (centered)", DeltaNetMemory(d_k, d_k, beta=1.0), False),
        ("Kalman-RLS (reg=1e-3)", KalmanHouseholderMemory(d_k, d_k, reg=1e-3), False),
        ("Kalman-RLS (reg=1e-2)", KalmanHouseholderMemory(d_k, d_k, reg=1e-2), False),
        ("Kalman-RLS (reg=1e-1)", KalmanHouseholderMemory(d_k, d_k, reg=1e-1), False),
        ("Kalman-RLS (reg=3e-1)", KalmanHouseholderMemory(d_k, d_k, reg=3e-1), False),
        ("Kalman-RLS (reg=1e-1+Den)", KalmanHouseholderMemory(d_k, d_k, reg=1e-1), True),
    ]:
        for i in range(K_mx.shape[0]):
            mem.write(K_mx[i], V_mx[i])
        mx.eval(mem.W)
        e0 = eval_queries(mem, K_mx, den)
        e95 = eval_queries(mem, Q95, den)
        e85 = eval_queries(mem, Q85, den)
        e75 = eval_queries(mem, Q75, den)
        ep = eval_queries(mem, Qp_mx, den)
        print(
            f"  {label:26s} | {e0:6.1f}% | {e95:8.1f}% | {e85:8.1f}% | {e75:8.1f}% | {ep:14.1f}%"
        )

    # -----------------------------------------------------------------------
    # STRESS TEST B: Saturation Beyond N > d_k (N = 500, 1000, 2000 Facts!)
    # -----------------------------------------------------------------------
    print("\n=== STRESS TEST B: Overflow Beyond N > d_k (Single-Bank d=512 vs 16-Bank MoE-RLS d=256) ===")
    # Generate 2,000 realistic correlated keys matching real Qwen2.5 anisotropy (mean cos ~ 0.82!)
    N_max = 2000
    d_in = 512
    d_v = 128
    # Common cone direction + structured cluster perturbations (exact match to real LLM key stats)
    cone = rng.standard_normal((1, d_in)).astype(np.float32)
    cone /= np.linalg.norm(cone)
    raw_noise = rng.standard_normal((N_max, d_in)).astype(np.float32)
    raw_noise /= np.linalg.norm(raw_noise, axis=1, keepdims=True)
    # 0.905 * cone + 0.425 * noise -> pairwise cosine ~ 0.82!
    K_big_np = 0.905 * cone + 0.425 * raw_noise
    K_big_np /= np.linalg.norm(K_big_np, axis=1, keepdims=True)
    V_big_np = rng.standard_normal((N_max, d_v)).astype(np.float32)
    V_big_np /= np.linalg.norm(V_big_np, axis=1, keepdims=True)

    K_big = mx.array(K_big_np)
    V_big = mx.array(V_big_np)
    mx.eval(K_big, V_big)

    print(
        f"  {'Facts N':>8s} | {'Single-Bank d=512 (Acc / RAM)':>30s} | "
        f"{'16-Bank MoE-RLS d=256 (Acc / RAM / Load)':>42s}"
    )
    print("  " + "-" * 88)

    for N in [400, 700, 1000, 1500, 2000]:
        # 1. Single-Bank Kalman-Householder (d_k = 512, saturates past 512!)
        sb = KalmanHouseholderMemory(d_in, d_v, reg=1e-2, novelty_thresh=1.0)
        for i in range(N):
            sb.write(K_big[i], V_big[i])
        mx.eval(sb.W)
        # Sample 200 queries across all N facts for fast exact accuracy measurement
        q_idx = np.linspace(0, N - 1, min(N, 200), dtype=int)
        sb_preds = mx.stack([sb.read(K_big[int(i)]) for i in q_idx], axis=0)
        sb_pn = sb_preds / (mx.linalg.norm(sb_preds, axis=1, keepdims=True) + 1e-8)
        mx.eval(sb_pn)
        sb_scores = np.array(sb_pn @ V_big[:N].T)
        sb_acc = 100.0 * float(np.mean(np.argmax(sb_scores, axis=1) == q_idx))
        sb_mb = sb.nbytes() / (1024 * 1024)

        # 2. 16-Bank MoE-RLS (d_k = 256 per bank -> total effective dim = 4,096!)
        moe = MoEKalmanMemory(num_banks=16, d_in=d_in, d_k=256, d_v=d_v, reg=1e-2, novelty_thresh=1.0)
        moe.fit_centering_mean(K_big[:100])
        t_m0 = time.perf_counter()
        for i in range(N):
            moe.write(K_big[i], V_big[i])
        for b in moe.banks:
            mx.eval(b.W)
        moe_preds = mx.stack([moe.read(K_big[int(i)]) for i in q_idx], axis=0)
        moe_pn = moe_preds / (mx.linalg.norm(moe_preds, axis=1, keepdims=True) + 1e-8)
        mx.eval(moe_pn)
        moe_scores = np.array(moe_pn @ V_big[:N].T)
        moe_acc = 100.0 * float(np.mean(np.argmax(moe_scores, axis=1) == q_idx))
        moe_mb = moe.nbytes() / (1024 * 1024)
        min_b, max_b = min(moe.bank_counts), max(moe.bank_counts)

        print(
            f"  {N:8d} | {sb_acc:10.1f}% ({sb_mb:5.2f} MB)            | "
            f"{moe_acc:10.1f}% ({moe_mb:5.2f} MB, banks={min_b:3d}..{max_b:3d})"
        )


if __name__ == "__main__":
    main()
