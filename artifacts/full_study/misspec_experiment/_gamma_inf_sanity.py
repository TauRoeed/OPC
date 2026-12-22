"""Quick γ→∞ sanity: residual/linear SD ratio, flip vs γ=0, mean CTR after b' recalib."""
from __future__ import annotations

import numpy as np
from pathlib import Path
from scipy.special import expit

from utils.representation_bias import WorldConfig, build_world, parse_bias


def load_ml_emb(emb_dir: str = "BPR/embeddings"):
    root = Path(emb_dir)
    return (
        np.load(root / "ml_user_factors.npy"),
        np.load(root / "ml_item_factors.npy"),
        np.load(root / "ml_item_bias.npy"),
    )


def score_argmax(env, users, acts):
    dots = env.emb_x[users] @ env.emb_a[acts].T
    scores = float(env.scale) * dots + float(getattr(env, "offset_prime", env.offset))
    if getattr(env, "residual_active", False):
        phi = np.stack([env._phi_pairs(users, np.full(len(users), int(a))) for a in acts], axis=1)
        scores = scores + float(env.gamma) * float(env.alpha) * phi
    return scores.argmax(axis=1)


def main():
    rng = np.random.default_rng(0)
    X, A, item_bias = load_ml_emb()
    seed = 310
    bias = "high"
    cfg = WorldConfig()
    specs = [
        ("softand", "m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2"),
        ("softthresh", "m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2"),
        ("rstar", "m=4,s=1,psi=tanh,proj_tag=default,norm=v2"),
    ]
    gammas = [0.0, 4.0, 100.0]
    for kind, spec in specs:
        print(f"\n=== {kind} ===")
        worlds = {}
        for g in gammas:
            w = build_world(
                X, A, bias, seed=seed, config=cfg, item_bias=item_bias,
                residual_gamma=g, residual_kind=(kind if g > 0 else "none"), residual_spec=spec,
            )
            worlds[g] = w
        env0 = worlds[0.0]["env"]
        users = rng.integers(0, env0.emb_x.shape[0], size=400)
        acts = rng.choice(env0.emb_a.shape[0], size=200, replace=False)
        u_p = rng.integers(0, env0.emb_x.shape[0], size=8000)
        a_p = rng.integers(0, env0.emb_a.shape[0], size=8000)
        arg0 = score_argmax(env0, users, acts)
        for g in gammas:
            env = worlds[g]["env"]
            dots = np.einsum("ij,ij->i", env.emb_x[u_p], env.emb_a[a_p], dtype=np.float64)
            lin = float(env.scale) * dots
            if getattr(env, "residual_active", False):
                phi = env._phi_pairs(u_p, a_p)
                res = float(env.gamma) * float(env.alpha) * phi
            else:
                res = np.zeros_like(lin)
            off = float(getattr(env, "offset_prime", env.offset))
            logit = lin + off + res
            sd_lin, sd_res = float(np.std(lin)), float(np.std(res))
            ratio = sd_res / max(sd_lin, 1e-12)
            arg = score_argmax(env, users, acts)
            flip = float((arg != arg0).mean()) if g > 0 else 0.0
            print(
                f"  γ={g:5g}  sd_lin={sd_lin:.3f}  sd_res={sd_res:.3f}  ratio={ratio:.1f}  "
                f"mean_q={float(expit(logit).mean()):.4f}  "
                f"logging_ctr={worlds[g].get('logging_ctr', worlds[g].get('world',{}).get('logging_ctr_softmax', float('nan'))):}  "
                f"flip_vs_0={flip:.3f}  kind={getattr(env,'kind','none')}"
            )
            ww = worlds[g].get("world", {})
            print(
                f"         ref_ctr={ww.get('reference_ctr')}  best_ctr={ww.get('best_item_ctr')}  "
                f"log_ctr={ww.get('logging_ctr_softmax')}"
            )


if __name__ == "__main__":
    main()
