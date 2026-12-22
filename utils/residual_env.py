"""Nonlinear truth residual on top of ``SyntheticBanditEnv``.

logit*(u,a) = scale * <x_u, a_a> + offset' + gamma * alpha * phi_std(u,a)

Families (``kind``):
  rstar      — even nonlinearity on projected coords (v1: DC+unit both-sides, ⊥ no-op;
               norm=v2: shared proj + DC + real ⊥ + unit-sd one-sided, like SoftAND)
  rsquare    — double-centered psi(z1) foil on the linear score
  nc1        — feature-independent noise, variance-matched, double-centered
  pl         — placebo bilinear (v1: DC+unit-sd; latent-alt / norm=v2: no ⊥)
  softand    — SoftAND* thresholded softplus concordance + ⊥ + unit-sd (norm=v2)
  softthresh — softplus threshold on standardized z2 + ⊥ + unit-sd (norm=v2)
  cosine     — exploratory directional alignment + ⊥ + unit-sd (norm=v2)
  none       — gamma ignored; identical to the base env

gamma = 0 returns the base linear click model (no residual float ops on the hot path).

See ``PROTOCOL_APPROVAL_latent_alt.md`` for SoftAND*/SoftThresh/PL G6 math.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
from scipy.special import expit

from utils.seeding import derive_seed
from utils.simulation_utils import SyntheticBanditEnv

ResidualKind = Literal[
    "none", "rstar", "rsquare", "nc1", "pl", "softand", "softthresh", "cosine"
]
PSI_KINDS = ("square", "tanh")
LATENT_KINDS = ("softand", "softthresh", "cosine")
FACTORED_HOT_KINDS = ("rstar", "pl", "nc1", "softand", "cosine")


def parse_residual_spec(spec: str | dict | None) -> dict:
    """Parse ``s=1,m=4,psi=tanh`` (v1) or latent-alt keys into a normalized dict."""
    out: dict = {
        "s": 1.0,
        "m": 4,
        "psi": "tanh",
        "c": 1.0,
        "gate_s": 0.25,
        "tau": 1.0,
        "s_th": 0.25,
        "proj_tag": "default",
        "norm": "v1",
        # NC1 only: after unit_sd, multiply φ by nc1_amp.
        # Default 0.5 matches misspec-DR-v1 effective NC1 loudness (v1 double-divided factors ⇒ sd≈0.5).
        "nc1_amp": 0.5,
        # C3 catalog-aware residual loudness (PROTOCOL_DRAFT_catalog_amp.md): multiplies φ after unit-sd.
        # 1.0 = unchanged. Modes set at make_residual_env when catalog_amp_mode != none.
        "catalog_amp": 1.0,
        "catalog_amp_mode": "none",
        "catalog_amp_ref_nA": 3533,
        "catalog_amp_ref_nU": 6038,
        # C2 / P3: phi_norm=catalog|support_topk|head_match (PROTOCOL_DRAFT_head_match.md).
        # support_topk: force sd(φ)=1 on clean top-K (C2 FAIL).
        # head_match: scale so sd(φ on top-K)=head_ref_sd (ml head σ), keep structure.
        "phi_norm": "catalog",
        "support_k": 1766,
        "head_ref_sd": 1.0,
        # L1: logger-null / center on clean top-K (PROTOCOL_DRAFT_logger_null.md).
        # none | logger_topk (hard zero, FAIL) | logger_topk_center (subtract mean on top-K).
        "phi_null": "none",
        "null_k": 200,
    }
    if spec is None:
        return out
    if isinstance(spec, dict):
        raw_items = {str(k).strip().lower(): v for k, v in spec.items()}
    else:
        raw_items = {}
        for part in str(spec).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"residual spec entries must be key=value, got {part!r}")
            k, v = part.split("=", 1)
            raw_items[k.strip().lower()] = v.strip()
    for k, v in raw_items.items():
        if k in ("s", "scale"):
            out["s"] = float(v)
        elif k == "m":
            out["m"] = int(v)
        elif k == "psi":
            out["psi"] = str(v).strip().lower()
        elif k == "c":
            out["c"] = float(v)
        elif k in ("gate_s", "softand_s", "ss"):
            out["gate_s"] = float(v)
        elif k == "tau":
            out["tau"] = float(v)
        elif k in ("s_th", "sth"):
            out["s_th"] = float(v)
        elif k in ("proj_tag", "tag"):
            out["proj_tag"] = str(v).strip()
        elif k == "norm":
            out["norm"] = str(v).strip().lower()
        elif k in ("nc1_amp", "amp"):
            out["nc1_amp"] = float(v)
        elif k in ("catalog_amp", "camp"):
            out["catalog_amp"] = float(v)
        elif k in ("catalog_amp_mode", "camp_mode"):
            out["catalog_amp_mode"] = str(v).strip().lower()
        elif k in ("catalog_amp_ref_na", "ref_na"):
            out["catalog_amp_ref_nA"] = int(float(v))
        elif k in ("catalog_amp_ref_nu", "ref_nu"):
            out["catalog_amp_ref_nU"] = int(float(v))
        elif k in ("phi_norm", "phinorm"):
            out["phi_norm"] = str(v).strip().lower()
        elif k in ("support_k", "supportk", "sk", "head_k", "headk"):
            out["support_k"] = int(float(v))
        elif k in ("head_ref_sd", "head_ref", "href"):
            out["head_ref_sd"] = float(v)
        elif k in ("phi_null", "phinull", "null"):
            out["phi_null"] = str(v).strip().lower()
        elif k in ("null_k", "nullk", "nk"):
            out["null_k"] = int(float(v))
        else:
            raise ValueError(f"unknown residual spec key {k!r}")
    if out["psi"] not in PSI_KINDS:
        raise ValueError(f"psi must be one of {PSI_KINDS}, got {out['psi']!r}")
    if int(out["m"]) < 1:
        raise ValueError(f"m must be >= 1, got {out['m']}")
    if out["norm"] not in ("v1", "v2"):
        raise ValueError(f"norm must be v1 or v2, got {out['norm']!r}")
    if not (np.isfinite(out["nc1_amp"]) and float(out["nc1_amp"]) > 0.0):
        raise ValueError(f"nc1_amp must be > 0, got {out['nc1_amp']!r}")
    if not (np.isfinite(out["catalog_amp"]) and float(out["catalog_amp"]) > 0.0):
        raise ValueError(f"catalog_amp must be > 0, got {out['catalog_amp']!r}")
    mode = str(out["catalog_amp_mode"])
    if mode not in ("none", "sqrt_na", "log_na", "sqrt_pairs", "na_025"):
        raise ValueError(
            f"catalog_amp_mode must be none|sqrt_na|log_na|sqrt_pairs|na_025, got {mode!r}"
        )
    phi_norm = str(out["phi_norm"]).lower()
    if phi_norm not in ("catalog", "support_topk", "head_match"):
        raise ValueError(f"phi_norm must be catalog|support_topk|head_match, got {phi_norm!r}")
    if int(out["support_k"]) < 1:
        raise ValueError(f"support_k must be >= 1, got {out['support_k']}")
    if not (np.isfinite(out["head_ref_sd"]) and float(out["head_ref_sd"]) > 0.0):
        raise ValueError(f"head_ref_sd must be > 0, got {out['head_ref_sd']!r}")
    phi_null = str(out["phi_null"]).lower()
    if phi_null not in ("none", "", "off", "logger_topk", "logger_topk_center", "topk_center"):
        raise ValueError(f"phi_null must be none|logger_topk|logger_topk_center, got {phi_null!r}")
    if phi_null in ("", "off"):
        phi_null = "none"
    if phi_null == "topk_center":
        phi_null = "logger_topk_center"
    if int(out["null_k"]) < 1:
        raise ValueError(f"null_k must be >= 1, got {out['null_k']}")
    out["m"] = int(out["m"])
    out["s"] = float(out["s"])
    out["c"] = float(out["c"])
    out["gate_s"] = float(out["gate_s"])
    out["tau"] = float(out["tau"])
    out["s_th"] = float(out["s_th"])
    out["proj_tag"] = str(out["proj_tag"])
    out["norm"] = str(out["norm"])
    out["nc1_amp"] = float(out["nc1_amp"])
    out["catalog_amp"] = float(out["catalog_amp"])
    out["catalog_amp_mode"] = str(out["catalog_amp_mode"])
    out["catalog_amp_ref_nA"] = int(out["catalog_amp_ref_nA"])
    out["catalog_amp_ref_nU"] = int(out["catalog_amp_ref_nU"])
    out["phi_norm"] = phi_norm
    out["support_k"] = int(out["support_k"])
    out["head_ref_sd"] = float(out["head_ref_sd"])
    out["phi_null"] = phi_null
    out["null_k"] = int(out["null_k"])
    return out


def resolve_catalog_amp(n_users: int, n_actions: int, spec: dict) -> float:
    """Catalog-aware φ multiplier (C3). ``none`` keeps explicit catalog_amp; modes override."""
    mode = str(spec.get("catalog_amp_mode", "none")).lower()
    explicit = float(spec.get("catalog_amp", 1.0))
    if mode in ("none", "", "off"):
        return explicit
    nA = max(int(n_actions), 2)
    nU = max(int(n_users), 2)
    ref_a = max(int(spec.get("catalog_amp_ref_nA", 3533)), 2)
    ref_u = max(int(spec.get("catalog_amp_ref_nU", 6038)), 2)
    if mode == "sqrt_na":
        return float(np.sqrt(nA / ref_a))
    if mode == "log_na":
        return float(np.sqrt(np.log(nA) / np.log(ref_a)))
    if mode == "sqrt_pairs":
        return float(np.sqrt((nU * nA) / (ref_u * ref_a)))
    if mode == "na_025":
        return float((nA / ref_a) ** 0.25)
    raise ValueError(f"unknown catalog_amp_mode {mode!r}")


def _catalog_amp_suffix(sp: dict) -> list[str]:
    """Emit C3/C2 keys when non-default so run keys / CSV retain amp settings."""
    parts: list[str] = []
    mode = str(sp.get("catalog_amp_mode", "none"))
    if mode not in ("none", "", "off"):
        parts.append(f"catalog_amp_mode={mode}")
        if int(sp.get("catalog_amp_ref_nA", 3533)) != 3533:
            parts.append(f"catalog_amp_ref_nA={int(sp['catalog_amp_ref_nA'])}")
        if int(sp.get("catalog_amp_ref_nU", 6038)) != 6038:
            parts.append(f"catalog_amp_ref_nU={int(sp['catalog_amp_ref_nU'])}")
    elif abs(float(sp.get("catalog_amp", 1.0)) - 1.0) > 1e-12:
        parts.append(f"catalog_amp={float(sp['catalog_amp']):g}")
    phi_norm = str(sp.get("phi_norm", "catalog"))
    if phi_norm not in ("catalog", "", "none"):
        parts.append(f"phi_norm={phi_norm}")
        if phi_norm in ("support_topk", "head_match"):
            parts.append(f"support_k={int(sp.get('support_k', 1766))}")
        if phi_norm == "head_match":
            parts.append(f"head_ref_sd={float(sp.get('head_ref_sd', 1.0)):g}")
    phi_null = str(sp.get("phi_null", "none"))
    if phi_null not in ("none", "", "off"):
        parts.append(f"phi_null={phi_null}")
        parts.append(f"null_k={int(sp.get('null_k', 200))}")
    return parts


def format_residual_spec(spec: dict | str | None, *, kind: str | None = None) -> str:
    """Stable run-key / CSV serialization. Latent kinds always emit their knobs."""
    sp = parse_residual_spec(spec)
    k = str(kind or "").lower()
    if k in LATENT_KINDS or (k == "pl" and sp["norm"] == "v2") or (k == "nc1" and sp["norm"] == "v2") or (
        k == "rstar" and sp["norm"] == "v2"
    ):
        parts = [f"m={sp['m']}", f"proj_tag={sp['proj_tag']}", f"norm={sp['norm']}"]
        if k == "softand":
            parts.extend([f"c={sp['c']:g}", f"gate_s={sp['gate_s']:g}"])
        elif k == "softthresh":
            parts.extend([f"tau={sp['tau']:g}", f"s_th={sp['s_th']:g}"])
        elif k == "nc1":
            parts.append(f"nc1_amp={sp['nc1_amp']:g}")
        elif k == "rstar":
            parts.extend([f"s={sp['s']:g}", f"psi={sp['psi']}"])
        elif k in ("pl", "cosine"):
            pass
        parts.extend(_catalog_amp_suffix(sp))
        return ",".join(parts)
    parts = [f"s={sp['s']:g}", f"m={sp['m']}", f"psi={sp['psi']}"]
    parts.extend(_catalog_amp_suffix(sp))
    return ",".join(parts)

def _psi(t: np.ndarray, *, kind: str, s: float) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    if kind == "square":
        return t * t - 1.0
    return np.tanh(float(s) * (t * t - 1.0))


def _softplus(x: np.ndarray) -> np.ndarray:
    """Elementwise softplus, β=1, stable branch."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    pos = x > 0.0
    out[pos] = x[pos] + np.log1p(np.exp(-x[pos]))
    out[~pos] = np.log1p(np.exp(x[~pos]))
    return out


def _double_center_factors(fu: np.ndarray, fa: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """For phi = fu @ fa.T, return column-centered factors so phi is double-centered."""
    fu = np.asarray(fu, dtype=np.float64)
    fa = np.asarray(fa, dtype=np.float64)
    fu_c = fu - fu.mean(axis=0, keepdims=True)
    fa_c = fa - fa.mean(axis=0, keepdims=True)
    return fu_c, fa_c, 0.0


def _factor_sd(fu: np.ndarray, fa: np.ndarray) -> float:
    """Exact sd of phi = fu @ fa.T over all pairs (mean 0 when factors are column-centered)."""
    gu = (fu.T @ fu) / fu.shape[0]
    ga = (fa.T @ fa) / fa.shape[0]
    second = float(np.sum(gu * ga))
    return float(np.sqrt(max(second, 1e-300)))


def _unit_sd_factors(fu: np.ndarray, fa: np.ndarray, *, norm: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale factors so pair-field sd(phi)=1. norm=v2 divides one side only; v1 divides both (legacy)."""
    sd = _factor_sd(fu, fa)
    sd = max(sd, 1e-300)
    if norm == "v2":
        return fu / sd, fa, 1.0
    return fu / sd, fa / sd, 1.0


def _taste_slice(X: np.ndarray, A: np.ndarray, taste_dim: int | None) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    d = int(X.shape[1] if taste_dim is None else taste_dim)
    if d < 1 or d > X.shape[1] or d > A.shape[1]:
        raise ValueError(f"taste_dim={d} incompatible with shapes {X.shape}, {A.shape}")
    return X[:, :d].copy(), A[:, :d].copy()


def _affine_design(X: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ũ=[1,X], Ỹ=[1,A] on taste features."""
    nU, d = X.shape
    nA = A.shape[0]
    U = np.concatenate([np.ones((nU, 1), dtype=np.float64), X], axis=1)
    Y = np.concatenate([np.ones((nA, 1), dtype=np.float64), A], axis=1)
    return U, Y


def _solve_bilinear_M(C: np.ndarray, Gu: np.ndarray, Gy: np.ndarray) -> np.ndarray:
    """Solve Gu M Gy = C for M (least-squares / pinv)."""
    # M = Gu^{+} C Gy^{+}
    Gu_i = np.linalg.pinv(Gu, rcond=1e-8)
    Gy_i = np.linalg.pinv(Gy, rcond=1e-8)
    return Gu_i @ C @ Gy_i


def _perp_factored(
    fu: np.ndarray, fa: np.ndarray, U: np.ndarray, Y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Remove P_S(fu@fa.T) via augmented factors [fu, U] @ [fa, -Y M.T].T."""
    Gu = U.T @ U
    Gy = Y.T @ Y
    C = (U.T @ fu) @ (fa.T @ Y)
    M = _solve_bilinear_M(C, Gu, Gy)
    sd_raw = _factor_sd(fu, fa)
    fu_aug = np.concatenate([fu, U], axis=1)
    fa_aug = np.concatenate([fa, -(Y @ M.T)], axis=1)
    sd_perp = _factor_sd(fu_aug, fa_aug)
    var_raw = max(sd_raw**2, 1e-300)
    retained = float((sd_perp**2) / var_raw)
    B_raw = float(max(0.0, 1.0 - retained))
    # G0a: bilinear share of the residual itself (second projection); exact ⊥ ⇒ ≈0.
    C2 = (U.T @ fu_aug) @ (fa_aug.T @ Y)
    M2 = _solve_bilinear_M(C2, Gu, Gy)
    fu2 = np.concatenate([fu_aug, U], axis=1)
    fa2 = np.concatenate([fa_aug, -(Y @ M2.T)], axis=1)
    sd2 = _factor_sd(fu2, fa2)
    B_perp = float(max(0.0, 1.0 - (sd2**2) / max(sd_perp**2, 1e-300)))
    diag = {
        "B_raw": B_raw,
        "B_pre_unit": B_perp,
        "retained_var": retained,
        "sd_raw": float(sd_raw),
        "sd_perp": float(sd_perp),
    }
    return fu_aug, fa_aug, M, diag


def _shared_proj_coords(
    X: np.ndarray, A: np.ndarray, *, seed: int, m: int, proj_tag: str
) -> tuple[np.ndarray, np.ndarray]:
    """z-scored projected coords; RNG key independent of kind/τ/c/γ."""
    d = X.shape[1]
    rng = np.random.default_rng(derive_seed(seed, "proj", f"m={m}", f"tag={proj_tag}"))
    G = rng.normal(size=(d, m))
    H = rng.normal(size=(d, m))
    t_u = X @ G
    t_a = A @ H
    t_u = t_u - t_u.mean(axis=0, keepdims=True)
    t_a = t_a - t_a.mean(axis=0, keepdims=True)
    sd_u = np.maximum(t_u.std(axis=0, keepdims=True), 1e-12)
    sd_a = np.maximum(t_a.std(axis=0, keepdims=True), 1e-12)
    return t_u / sd_u, t_a / sd_a


def _catalog_z2_moments(t_u: np.ndarray, t_a: np.ndarray, scale_m: float) -> tuple[float, float]:
    """Exact mean/sd of z2 = scale_m * t_u @ t_a.T over the full catalog."""
    # E[z2] = scale_m * sum_k E[t_u_k] E[t_a_k] = 0 after column z-score
    # E[z2^2] = scale_m^2 * sum_{k,l} E[tu_k tu_l] E[ta_k ta_l]
    gu = (t_u.T @ t_u) / t_u.shape[0]
    ga = (t_a.T @ t_a) / t_a.shape[0]
    second = float(scale_m**2 * np.sum(gu * ga))
    return 0.0, float(np.sqrt(max(second, 1e-300)))


def _perp_softthresh_catalog(
    t_u: np.ndarray,
    t_a: np.ndarray,
    *,
    scale_m: float,
    z_mu: float,
    z_sd: float,
    tau: float,
    s_th: float,
    U: np.ndarray,
    Y: np.ndarray,
) -> tuple[np.ndarray, float, dict]:
    """One catalog pass: fit M for softplus((z̃2−τ)/s_th) and return exact pair-sd of residual."""
    nU, nA = t_u.shape[0], t_a.shape[0]
    Gu = U.T @ U
    Gy = Y.T @ Y
    dU, dY = U.shape[1], Y.shape[1]
    C = np.zeros((dU, dY), dtype=np.float64)
    sum_phi = 0.0
    sum_phi2 = 0.0
    step = max(1, min(256, nU))
    for u0 in range(0, nU, step):
        u1 = min(u0 + step, nU)
        z2 = scale_m * (t_u[u0:u1] @ t_a.T)
        z_t = (z2 - z_mu) / z_sd
        raw = _softplus((z_t - float(tau)) / float(s_th))
        C += U[u0:u1].T @ raw @ Y
        sum_phi += float(raw.sum())
        sum_phi2 += float(np.square(raw).sum())
    N = float(nU * nA)
    mean_phi = sum_phi / N
    var_phi = max(sum_phi2 / N - mean_phi**2, 0.0)
    M = _solve_bilinear_M(C, Gu, Gy)
    # E[(phi - U M Y^T)^2] = E[phi^2] - 2 tr(M^T C)/N + tr(M^T Gu M Gy)/N
    # but phi here is raw; projector fits uncentered. Use residual second moment about 0 of phi_⊥.
    cross = float(np.trace(M.T @ C)) / N
    quad = float(np.trace(M.T @ Gu @ M @ Gy)) / N
    # residual mean: mean(phi) - mean(U) M mean(Y)^T — with U,Y including ones this is exact via
    # row/col structure; for sd of (phi - P phi) use E[phi_⊥^2] - E[phi_⊥]^2.
    # E[phi_⊥] = mean_phi - (U.mean @ M @ Y.mean)
    mean_perp = mean_phi - float(U.mean(axis=0) @ M @ Y.mean(axis=0))
    e_phi2_perp = (sum_phi2 / N) - 2.0 * cross + quad
    var_perp = max(e_phi2_perp - mean_perp**2, 0.0)
    sd_perp = float(np.sqrt(max(var_perp, 1e-300)))
    sd_raw = float(np.sqrt(max(var_phi, 1e-300)))
    retained = float(var_perp / max(var_phi, 1e-300))
    B_raw = float(max(0.0, 1.0 - retained))
    # Second LS on the residual field (streamed) to get B(φ_⊥).
    C_r = np.zeros((dU, dY), dtype=np.float64)
    sum_r = 0.0
    sum_r2 = 0.0
    for u0 in range(0, nU, step):
        u1 = min(u0 + step, nU)
        z2 = scale_m * (t_u[u0:u1] @ t_a.T)
        z_t = (z2 - z_mu) / z_sd
        raw = _softplus((z_t - float(tau)) / float(s_th))
        corr = U[u0:u1] @ M @ Y.T
        resid = raw - corr
        C_r += U[u0:u1].T @ resid @ Y
        sum_r += float(resid.sum())
        sum_r2 += float(np.square(resid).sum())
    M_r = _solve_bilinear_M(C_r, Gu, Gy)
    mean_r = sum_r / N
    cross_r = float(np.trace(M_r.T @ C_r)) / N
    quad_r = float(np.trace(M_r.T @ Gu @ M_r @ Gy)) / N
    mean_r2 = mean_r - float(U.mean(axis=0) @ M_r @ Y.mean(axis=0))
    e_r2_perp = (sum_r2 / N) - 2.0 * cross_r + quad_r
    var_r2 = max(e_r2_perp - mean_r2**2, 0.0)
    B_perp = float(max(0.0, 1.0 - var_r2 / max(var_perp, 1e-300)))
    diag = {
        "B_raw": B_raw,
        "B_pre_unit": B_perp,
        "retained_var": retained,
        "sd_raw": sd_raw,
        "sd_perp": sd_perp,
        "mean_raw": float(mean_phi),
        "mean_perp": float(mean_perp),
    }
    return M, sd_perp, diag


@dataclass
class ResidualBanditEnv:
    """Click model = linear SyntheticBanditEnv logit + gamma * alpha * phi_std."""

    base: SyntheticBanditEnv
    gamma: float = 0.0
    kind: str = "none"
    alpha: float = 1.0
    spec: dict = field(default_factory=lambda: parse_residual_spec(None))
    # factored residual: phi = fu @ fa.T (after build: unit-sd)
    fu: np.ndarray | None = None  # (n_users, m_aug)
    fa: np.ndarray | None = None  # (n_actions, m_aug)
    # rsquare foil
    z_mean: float = 0.0
    z_sd: float = 1.0
    row_mean: np.ndarray | None = None
    col_mean: np.ndarray | None = None
    grand_mean: float = 0.0
    phi_sd: float = 1.0
    offset_prime: float | None = None
    # softthresh hot path
    t_u: np.ndarray | None = None
    t_a: np.ndarray | None = None
    soft_U: np.ndarray | None = None
    soft_Y: np.ndarray | None = None
    soft_M: np.ndarray | None = None
    z2_mu: float = 0.0
    z2_sd: float = 1.0
    # L1: per-user clean top-K action indices (nU, K); None = no nulling/centering
    null_topk: np.ndarray | None = None
    # L1 center: per-user mean φ on top-K (nU,); subtracted from all φ(u,·)
    phi_center_u: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)

    @property
    def emb_x(self) -> np.ndarray:
        return self.base.emb_x

    @property
    def emb_a(self) -> np.ndarray:
        return self.base.emb_a

    @property
    def scale(self) -> float:
        return float(self.base.scale)

    @property
    def offset(self) -> float:
        return float(self.base.offset if self.offset_prime is None else self.offset_prime)

    @property
    def ctr(self) -> float:
        return float(self.base.ctr)

    @property
    def residual_active(self) -> bool:
        return float(self.gamma) != 0.0 and str(self.kind) not in ("none", "", "identity")

    def _linear_logit_block(self, users: np.ndarray, a0: int, a1: int) -> np.ndarray:
        dots = (self.emb_x[users] @ self.emb_a[a0:a1].T).astype(np.float64)
        return float(self.scale) * dots + float(self.offset)

    def _phi_softthresh_block(self, users: np.ndarray, a0: int, a1: int) -> np.ndarray:
        scale_m = 1.0 / np.sqrt(int(self.spec["m"]))
        z2 = scale_m * (self.t_u[users] @ self.t_a[a0:a1].T)
        z_t = (z2 - float(self.z2_mu)) / float(self.z2_sd)
        raw = _softplus((z_t - float(self.spec["tau"])) / float(self.spec["s_th"]))
        corr = self.soft_U[users] @ self.soft_M @ self.soft_Y[a0:a1].T
        return (raw - corr) / float(self.phi_sd)

    def _phi_softthresh_pairs(self, users: np.ndarray, actions: np.ndarray) -> np.ndarray:
        scale_m = 1.0 / np.sqrt(int(self.spec["m"]))
        z2 = scale_m * np.einsum("ij,ij->i", self.t_u[users], self.t_a[actions], dtype=np.float64)
        z_t = (z2 - float(self.z2_mu)) / float(self.z2_sd)
        raw = _softplus((z_t - float(self.spec["tau"])) / float(self.spec["s_th"]))
        corr = np.einsum(
            "ij,ij->i",
            self.soft_U[users],
            (self.soft_Y[actions] @ self.soft_M.T),
            dtype=np.float64,
        )
        return (raw - corr) / float(self.phi_sd)

    def _apply_logger_null_block(self, users: np.ndarray, a0: int, a1: int, phi: np.ndarray) -> np.ndarray:
        out = phi
        if self.phi_center_u is not None:
            out = out - self.phi_center_u[users][:, None]
        if self.null_topk is not None and self.phi_center_u is None:
            # hard-null mode only when center is unset
            top = self.null_topk[users]  # (B, K)
            actions = np.arange(a0, a1, dtype=np.int64)  # (W,)
            mask = (top[:, :, None] == actions[None, None, :]).any(axis=1)  # (B, W)
            out = out.copy()
            out[mask] = 0.0
        return out

    def _apply_logger_null_pairs(self, users: np.ndarray, actions: np.ndarray, phi: np.ndarray) -> np.ndarray:
        out = phi
        if self.phi_center_u is not None:
            out = out - self.phi_center_u[users]
        if self.null_topk is not None and self.phi_center_u is None:
            top = self.null_topk[users]
            mask = (top == actions[:, None]).any(axis=1)
            out = out.copy()
            out[mask] = 0.0
        return out

    def _phi_block(self, users: np.ndarray, a0: int, a1: int) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64)
        if not self.residual_active:
            return np.zeros((len(users), a1 - a0), dtype=np.float64)
        if self.kind == "rsquare":
            dots = (self.emb_x[users] @ self.emb_a[a0:a1].T).astype(np.float64)
            z = (dots - float(self.z_mean)) / float(self.z_sd)
            raw = _psi(z, kind=self.spec["psi"], s=float(self.spec["s"]))
            rm = self.row_mean[users][:, None]
            cm = self.col_mean[a0:a1][None, :]
            centered = raw - rm - cm + float(self.grand_mean)
            phi = centered / float(self.phi_sd)
        elif self.kind == "softthresh":
            phi = self._phi_softthresh_block(users, a0, a1)
        else:
            phi = (self.fu[users] @ self.fa[a0:a1].T).astype(np.float64)
        return self._apply_logger_null_block(users, a0, a1, phi)

    def _phi_pairs(self, users: np.ndarray, actions: np.ndarray) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64)
        actions = np.asarray(actions, dtype=np.int64)
        if not self.residual_active:
            return np.zeros(len(users), dtype=np.float64)
        if self.kind == "rsquare":
            dots = np.einsum("ij,ij->i", self.emb_x[users], self.emb_a[actions], dtype=np.float64)
            z = (dots - float(self.z_mean)) / float(self.z_sd)
            raw = _psi(z, kind=self.spec["psi"], s=float(self.spec["s"]))
            centered = raw - self.row_mean[users] - self.col_mean[actions] + float(self.grand_mean)
            phi = centered / float(self.phi_sd)
        elif self.kind == "softthresh":
            phi = self._phi_softthresh_pairs(users, actions)
        else:
            phi = np.einsum("ij,ij->i", self.fu[users], self.fa[actions], dtype=np.float64)
        return self._apply_logger_null_pairs(users, actions, phi)

    def logit_block(self, users: np.ndarray, a0: int, a1: int) -> np.ndarray:
        logit = self._linear_logit_block(users, a0, a1)
        if self.residual_active:
            logit = logit + float(self.gamma) * float(self.alpha) * self._phi_block(users, a0, a1)
        return logit

    def reward_prob(self, users: np.ndarray, actions: np.ndarray) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64)
        actions = np.asarray(actions, dtype=np.int64)
        if not self.residual_active:
            return self.base.reward_prob(users, actions)
        dots = np.einsum("ij,ij->i", self.emb_x[users], self.emb_a[actions], dtype=np.float64)
        logit = float(self.scale) * dots + float(self.offset)
        logit = logit + float(self.gamma) * float(self.alpha) * self._phi_pairs(users, actions)
        return expit(logit)

    def reward_prob_block(self, users: np.ndarray, a0: int, a1: int) -> np.ndarray:
        if not self.residual_active:
            return self.base.reward_prob_block(users, a0, a1)
        return expit(self.logit_block(users, a0, a1))

    def q_block_torch(self, user_idx: torch.Tensor, device=None) -> torch.Tensor:
        """q(u, ·) for the given user indices, float32 on ``device``."""
        device = device or user_idx.device
        users = user_idx.detach().cpu().numpy().astype(np.int64)
        n_actions = int(self.emb_a.shape[0])
        out = np.empty((len(users), n_actions), dtype=np.float32)
        step = 8192
        for a0 in range(0, n_actions, step):
            a1 = min(a0 + step, n_actions)
            out[:, a0:a1] = self.reward_prob_block(users, a0, a1).astype(np.float32)
        return torch.as_tensor(out, dtype=torch.float32, device=device)


def _project_orthogonal_to_linear(fu: np.ndarray, fa: np.ndarray, X: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Legacy no-op kept for v1 rstar/pl call sites. Do not use for latent-alt."""
    _ = (X, A)
    return fu, fa


def build_residual_factors(
    X: np.ndarray,
    A: np.ndarray,
    *,
    kind: str,
    seed: int,
    spec: dict | None = None,
    alpha: float = 1.0,
    taste_dim: int | None = None,
) -> dict:
    """Build residual bookkeeping (factors or softthresh stats) at unit sd, gamma-free."""
    kind = str(kind).lower()
    spec = parse_residual_spec(spec)
    if kind in LATENT_KINDS:
        spec = {**spec, "norm": "v2"}
    X, A = _taste_slice(X, A, taste_dim)
    nU, d = X.shape
    nA = A.shape[0]
    m = int(spec["m"])
    norm = str(spec["norm"])

    if kind in ("none", ""):
        return {"kind": "none", "spec": spec, "fu": None, "fa": None, "diagnostics": {}}

    if kind == "rsquare":
        s_mean = float(X.mean(axis=0) @ A.mean(axis=0))
        second = float(np.sum((X.T @ X / nU) * (A.T @ A / nA)))
        s_sd = float(np.sqrt(max(second - s_mean**2, 1e-300)))
        row_acc = np.zeros(nU, dtype=np.float64)
        col_acc = np.zeros(nA, dtype=np.float64)
        total = 0.0
        step_u = max(1, min(512, nU))
        for u0 in range(0, nU, step_u):
            u1 = min(u0 + step_u, nU)
            dots = X[u0:u1] @ A.T
            z = (dots - s_mean) / s_sd
            raw = _psi(z, kind=spec["psi"], s=float(spec["s"]))
            row_acc[u0:u1] = raw.mean(axis=1)
            col_acc += raw.sum(axis=0)
            total += float(raw.sum())
        grand = total / (nU * nA)
        col_mean = col_acc / nU
        row_mean = row_acc
        std_rng = np.random.default_rng(derive_seed(seed, "residual", "std", kind))
        n_pairs = min(2_000_000, nU * nA)
        us = std_rng.integers(0, nU, size=n_pairs)
        a_s = std_rng.integers(0, nA, size=n_pairs)
        dots = np.einsum("ij,ij->i", X[us], A[a_s], dtype=np.float64)
        z = (dots - s_mean) / s_sd
        raw = _psi(z, kind=spec["psi"], s=float(spec["s"]))
        centered = raw - row_mean[us] - col_mean[a_s] + grand
        phi_sd = max(float(np.std(centered)), 1e-12)
        return {
            "kind": kind, "spec": spec, "fu": None, "fa": None,
            "z_mean": s_mean, "z_sd": s_sd, "row_mean": row_mean.astype(np.float64),
            "col_mean": col_mean.astype(np.float64), "grand_mean": float(grand), "phi_sd": phi_sd,
            "diagnostics": {},
        }

    # --- latent-alt / shared-proj families (incl. rstar norm=v2) ---
    if kind in LATENT_KINDS or (kind in ("pl", "nc1", "rstar") and norm == "v2"):
        return _build_latent_or_v2(
            X, A, kind=kind, seed=seed, spec=spec, alpha=alpha,
        )

    # --- v1 path (rstar / pl / nc1) ---
    rng = np.random.default_rng(derive_seed(seed, "residual", kind, f"m={m}", f"psi={spec['psi']}"))
    if kind == "nc1":
        fu = rng.normal(size=(nU, m))
        fa = rng.normal(size=(nA, m))
        fu, fa, _ = _double_center_factors(fu, fa)
        fu, fa, _ = _unit_sd_factors(fu, fa, norm="v1")
        return {"kind": kind, "spec": spec, "fu": fu.astype(np.float64), "fa": fa.astype(np.float64),
                "phi_sd": 1.0, "diagnostics": {}}

    P = rng.normal(size=(d, m))
    R = rng.normal(size=(d, m))
    t_u = X @ P
    t_a = A @ R
    sd_u = np.maximum(np.std(t_u, axis=0, keepdims=True), 1e-12)
    sd_a = np.maximum(np.std(t_a, axis=0, keepdims=True), 1e-12)
    t_u = t_u / sd_u
    t_a = t_a / sd_a
    scale_m = 1.0 / np.sqrt(m)
    if kind == "pl":
        fu = scale_m * t_u
        fa = t_a
    elif kind == "rstar":
        fu = scale_m * _psi(t_u, kind=spec["psi"], s=float(spec["s"]))
        fa = _psi(t_a, kind=spec["psi"], s=float(spec["s"]))
    else:
        raise ValueError(f"unknown residual kind {kind!r}")
    fu, fa = _project_orthogonal_to_linear(fu, fa, X, A)
    fu, fa, _ = _double_center_factors(fu, fa)
    fu, fa, _ = _unit_sd_factors(fu, fa, norm="v1")
    return {
        "kind": kind, "spec": spec, "fu": fu.astype(np.float64), "fa": fa.astype(np.float64),
        "phi_sd": 1.0, "alpha": float(alpha), "diagnostics": {},
    }


def _build_latent_or_v2(
    X: np.ndarray,
    A: np.ndarray,
    *,
    kind: str,
    seed: int,
    spec: dict,
    alpha: float,
) -> dict:
    m = int(spec["m"])
    proj_tag = str(spec["proj_tag"])
    nU, nA = X.shape[0], A.shape[0]
    U, Y = _affine_design(X, A)
    scale_m = 1.0 / np.sqrt(m)

    if kind == "nc1":
        rng = np.random.default_rng(derive_seed(seed, "residual", "nc1", f"m={m}", f"tag={proj_tag}"))
        fu = rng.normal(size=(nU, m))
        fa = rng.normal(size=(nA, m))
        fu, fa, _ = _double_center_factors(fu, fa)
        fu, fa, M, diag = _perp_factored(fu, fa, U, Y)
        if diag["sd_perp"] < 1e-8 * max(diag["sd_raw"], 1e-300):
            raise RuntimeError("nc1 residual vanished under ⊥ (G0b fail)")
        if diag["retained_var"] < 0.10:
            diag["g0b_fail"] = True
        fu, fa, _ = _unit_sd_factors(fu, fa, norm="v2")
        # Match misspec-DR-v1 NC1 loudness (legacy both-side /sd ⇒ effective pair-sd ≈ 0.5).
        amp = float(spec.get("nc1_amp", 0.5))
        fu = fu * amp
        diag = {**diag, "nc1_amp": amp, "phi_sd_effective": amp}
        return {
            "kind": kind, "spec": spec, "fu": fu.astype(np.float64), "fa": fa.astype(np.float64),
            "phi_sd": float(amp), "alpha": float(alpha), "diagnostics": diag, "soft_M": M,
        }

    t_u, t_a = _shared_proj_coords(X, A, seed=seed, m=m, proj_tag=proj_tag)

    if kind == "pl":
        # G6 foil: unit_sd(DC(z2)), never ⊥
        fu = scale_m * t_u
        fa = t_a.copy()
        fu, fa, _ = _double_center_factors(fu, fa)
        fu, fa, _ = _unit_sd_factors(fu, fa, norm="v2")
        return {
            "kind": kind, "spec": spec, "fu": fu.astype(np.float64), "fa": fa.astype(np.float64),
            "phi_sd": 1.0, "alpha": float(alpha),
            "diagnostics": {"B_pre_unit": 1.0, "retained_var": 1.0, "note": "pl_no_perp"},
        }

    if kind == "rstar":
        # Even residual on shared proj coords, then real ⊥ + v2 unit-sd (novelty amplitude match).
        fu = scale_m * _psi(t_u, kind=spec["psi"], s=float(spec["s"]))
        fa = _psi(t_a, kind=spec["psi"], s=float(spec["s"]))
        fu, fa, _ = _double_center_factors(fu, fa)
        fu, fa, M, diag = _perp_factored(fu, fa, U, Y)
        if diag["sd_perp"] < 1e-8 * max(diag["sd_raw"], 1e-300):
            raise RuntimeError("rstar v2 residual vanished under ⊥")
        fu, fa, _ = _unit_sd_factors(fu, fa, norm="v2")
        return {
            "kind": kind, "spec": spec, "fu": fu.astype(np.float64), "fa": fa.astype(np.float64),
            "phi_sd": 1.0, "alpha": float(alpha), "diagnostics": diag, "soft_M": M,
        }

    if kind == "softand":
        c = float(spec["c"])
        gate_s = float(spec["gate_s"])
        fu = scale_m * _softplus((t_u - c) / gate_s)
        fa = _softplus((t_a - c) / gate_s)
        fu, fa, _ = _double_center_factors(fu, fa)
        fu, fa, M, diag = _perp_factored(fu, fa, U, Y)
        if diag["sd_perp"] < 1e-8 * max(diag["sd_raw"], 1e-300):
            raise RuntimeError("softand residual vanished under ⊥")
        fu, fa, _ = _unit_sd_factors(fu, fa, norm="v2")
        return {
            "kind": kind, "spec": spec, "fu": fu.astype(np.float64), "fa": fa.astype(np.float64),
            "phi_sd": 1.0, "alpha": float(alpha), "diagnostics": diag, "soft_M": M,
        }

    if kind == "cosine":
        eps = 1e-12
        nu = np.linalg.norm(t_u, axis=1, keepdims=True)
        na = np.linalg.norm(t_a, axis=1, keepdims=True)
        fu = np.where(nu <= eps, 0.0, t_u / np.maximum(nu, eps))
        fa = np.where(na <= eps, 0.0, t_a / np.maximum(na, eps))
        fu, fa, _ = _double_center_factors(fu, fa)
        fu, fa, M, diag = _perp_factored(fu, fa, U, Y)
        if diag["sd_perp"] < 1e-8 * max(diag["sd_raw"], 1e-300):
            raise RuntimeError("cosine residual vanished under ⊥")
        fu, fa, _ = _unit_sd_factors(fu, fa, norm="v2")
        return {
            "kind": kind, "spec": spec, "fu": fu.astype(np.float64), "fa": fa.astype(np.float64),
            "phi_sd": 1.0, "alpha": float(alpha), "diagnostics": diag, "soft_M": M,
        }

    if kind == "softthresh":
        z_mu, z_sd = _catalog_z2_moments(t_u, t_a, scale_m)
        M, sd_perp, diag = _perp_softthresh_catalog(
            t_u, t_a,
            scale_m=scale_m, z_mu=z_mu, z_sd=z_sd,
            tau=float(spec["tau"]), s_th=float(spec["s_th"]),
            U=U, Y=Y,
        )
        if sd_perp < 1e-8 * max(diag["sd_raw"], 1e-300):
            raise RuntimeError("softthresh residual vanished under ⊥")
        return {
            "kind": kind, "spec": spec, "fu": None, "fa": None,
            "t_u": t_u.astype(np.float64), "t_a": t_a.astype(np.float64),
            "soft_U": U.astype(np.float64), "soft_Y": Y.astype(np.float64),
            "soft_M": M.astype(np.float64),
            "z2_mu": float(z_mu), "z2_sd": float(z_sd),
            "phi_sd": float(sd_perp), "alpha": float(alpha), "diagnostics": diag,
        }

    raise ValueError(f"unknown residual kind {kind!r}")


def _apply_catalog_amp(factors: dict, amp: float, *, diag_key: str = "catalog_amp") -> dict:
    """Scale unit-sd φ by ``amp``. Factored: fu*=amp; softthresh/rsquare: phi_sd/=amp."""
    amp = float(amp)
    out = dict(factors)
    diag = dict(out.get("diagnostics") or {})
    diag[diag_key] = amp
    if abs(amp - 1.0) < 1e-15:
        out["diagnostics"] = diag
        return out
    fu = out.get("fu")
    if fu is not None:
        out["fu"] = np.asarray(fu, dtype=np.float64) * amp
        if "phi_sd" in out:
            out["phi_sd"] = float(out["phi_sd"]) * amp
        diag["phi_sd_effective"] = float(out.get("phi_sd", amp))
    else:
        phi_sd = float(out.get("phi_sd", 1.0))
        out["phi_sd"] = phi_sd / amp
        diag["phi_sd_effective"] = float(diag.get("phi_sd_effective", 1.0)) * amp
    out["diagnostics"] = diag
    return out


def _phi_sd_on_clean_topk(env: "ResidualBanditEnv", k: int, *, user_chunk: int = 256) -> float:
    """Empirical population sd of φ on clean top-K pairs (C2 support)."""
    from utils.candidate_sets import topk_indices_from_scores

    x = np.asarray(env.emb_x, dtype=np.float64)
    a = np.asarray(env.emb_a, dtype=np.float64)
    nU, nA = int(x.shape[0]), int(a.shape[0])
    k = int(min(max(int(k), 1), nA))
    sum_phi = 0.0
    sum_phi2 = 0.0
    n = 0
    a_t = a.T
    for u0 in range(0, nU, int(user_chunk)):
        u1 = min(u0 + int(user_chunk), nU)
        users = np.arange(u0, u1, dtype=np.int64)
        cand = topk_indices_from_scores((x[u0:u1] @ a_t).astype(np.float32), k)
        uu = np.repeat(users, k)
        aa = cand.reshape(-1)
        phi = env._phi_pairs(uu, aa).astype(np.float64)
        sum_phi += float(phi.sum())
        sum_phi2 += float(np.square(phi).sum())
        n += int(phi.size)
    if n < 2:
        return 1.0
    mean = sum_phi / n
    var = max(sum_phi2 / n - mean * mean, 0.0)
    return float(np.sqrt(max(var, 1e-300)))


def _clean_topk_indices(X: np.ndarray, A: np.ndarray, k: int, *, user_chunk: int = 256) -> np.ndarray:
    """Per-user top-K action indices under clean bilinear score (nU, K)."""
    nU, nA = int(X.shape[0]), int(A.shape[0])
    k = int(min(max(k, 1), nA))
    out = np.empty((nU, k), dtype=np.int64)
    for u0 in range(0, nU, user_chunk):
        u1 = min(u0 + user_chunk, nU)
        scores = X[u0:u1] @ A.T
        # argpartition then sort within top-k for stability
        part = np.argpartition(scores, -k, axis=1)[:, -k:]
        row = np.arange(u1 - u0)[:, None]
        order = np.argsort(scores[row, part], axis=1)[:, ::-1]
        out[u0:u1] = part[row, order]
    return out


def _phi_sd_outside_null(env: "ResidualBanditEnv", *, n_pairs: int = 2_000_000, seed: int = 0) -> float:
    """Empirical sd of φ on pairs outside each user's null top-K."""
    if env.null_topk is None:
        return 1.0
    nU, nA = int(env.emb_x.shape[0]), int(env.emb_a.shape[0])
    k = int(env.null_topk.shape[1])
    if k >= nA:
        return 1e-12
    rng = np.random.default_rng(seed)
    # rejection sample until enough off-support pairs
    got = 0
    sum_phi = 0.0
    sum_phi2 = 0.0
    batch = min(max(n_pairs // 4, 65536), n_pairs)
    attempts = 0
    while got < n_pairs and attempts < 40:
        attempts += 1
        us = rng.integers(0, nU, size=batch)
        a_s = rng.integers(0, nA, size=batch)
        top = env.null_topk[us]
        on = (top == a_s[:, None]).any(axis=1)
        keep = ~on
        if not np.any(keep):
            continue
        phi = env._phi_pairs(us[keep], a_s[keep])
        # temporarily need raw without considering that null already zeros — _phi_pairs zeros them,
        # so only keep off-support (already non-null). OK.
        sum_phi += float(phi.sum())
        sum_phi2 += float(np.square(phi).sum())
        got += int(phi.size)
    if got < 1000:
        return 1e-12
    mean = sum_phi / got
    var = max(sum_phi2 / got - mean * mean, 0.0)
    return float(np.sqrt(max(var, 1e-300)))


def make_residual_env(
    base: SyntheticBanditEnv,
    *,
    gamma: float,
    kind: str,
    seed: int,
    alpha: float,
    spec: dict | str | None = None,
    taste_dim: int | None = None,
) -> ResidualBanditEnv:
    """Wrap ``base`` with residual φ (catalog unit-sd × C3 amp × optional C2/L1)."""
    kind = str(kind).lower()
    spec = parse_residual_spec(spec)
    if kind in LATENT_KINDS:
        spec["norm"] = "v2"
    gamma = float(gamma)
    if gamma == 0.0 or kind in ("none", "", "identity"):
        return ResidualBanditEnv(
            base=base, gamma=0.0, kind="none", alpha=float(alpha), spec=spec,
            offset_prime=float(base.offset),
        )

    factors = build_residual_factors(
        base.emb_x, base.emb_a, kind=kind, seed=seed, spec=spec, alpha=alpha, taste_dim=taste_dim,
    )
    nU, nA = int(base.emb_x.shape[0]), int(base.emb_a.shape[0])
    camp = resolve_catalog_amp(nU, nA, spec)
    spec = {**spec, "catalog_amp": float(camp)}
    factors = _apply_catalog_amp(factors, camp, diag_key="catalog_amp")
    env = ResidualBanditEnv(
        base=base, gamma=gamma, kind=kind, alpha=float(alpha), spec=spec,
        fu=factors.get("fu"), fa=factors.get("fa"),
        z_mean=float(factors.get("z_mean", 0.0)), z_sd=float(factors.get("z_sd", 1.0)),
        row_mean=factors.get("row_mean"), col_mean=factors.get("col_mean"),
        grand_mean=float(factors.get("grand_mean", 0.0)), phi_sd=float(factors.get("phi_sd", 1.0)),
        offset_prime=float(base.offset),
        t_u=factors.get("t_u"), t_a=factors.get("t_a"),
        soft_U=factors.get("soft_U"), soft_Y=factors.get("soft_Y"), soft_M=factors.get("soft_M"),
        z2_mu=float(factors.get("z2_mu", 0.0)), z2_sd=float(factors.get("z2_sd", 1.0)),
        diagnostics=dict(factors.get("diagnostics") or {}),
    )
    phi_norm = str(spec.get("phi_norm", "catalog"))
    if phi_norm == "support_topk":
        k = int(spec.get("support_k", 1766))
        sd_s = _phi_sd_on_clean_topk(env, k)
        scale = 1.0 / max(sd_s, 1e-12)
        # mutate factors in-place on the live env
        if env.fu is not None:
            env.fu = np.asarray(env.fu, dtype=np.float64) * scale
            env.phi_sd = float(env.phi_sd) * scale
        else:
            env.phi_sd = float(env.phi_sd) / scale
        env.diagnostics = {
            **dict(env.diagnostics or {}),
            "phi_norm": "support_topk",
            "support_k": k,
            "support_phi_sd_pre": float(sd_s),
            "support_scale": float(scale),
        }
        env.spec = {**env.spec, "phi_norm": "support_topk", "support_k": k}
    elif phi_norm == "head_match":
        # P3: match ml head σ — scale = head_ref_sd / sd(φ on clean top-K); do NOT force unit head sd.
        k = int(spec.get("support_k", 650))
        ref = float(spec.get("head_ref_sd", 1.0))
        sd_s = _phi_sd_on_clean_topk(env, k)
        scale = float(ref) / max(sd_s, 1e-12)
        if env.fu is not None:
            env.fu = np.asarray(env.fu, dtype=np.float64) * scale
            env.phi_sd = float(env.phi_sd) * scale
        else:
            env.phi_sd = float(env.phi_sd) / scale
        env.diagnostics = {
            **dict(env.diagnostics or {}),
            "phi_norm": "head_match",
            "support_k": k,
            "head_ref_sd": float(ref),
            "head_phi_sd_pre": float(sd_s),
            "head_scale": float(scale),
        }
        env.spec = {
            **env.spec,
            "phi_norm": "head_match",
            "support_k": k,
            "head_ref_sd": float(ref),
        }
    phi_null = str(spec.get("phi_null", "none"))
    if phi_null == "logger_topk":
        nk = int(min(int(spec.get("null_k", 200)), nA))
        env.null_topk = _clean_topk_indices(env.emb_x, env.emb_a, nk)
        # re-unit-sd on complement so γ scale stays comparable
        sd_c = _phi_sd_outside_null(env, seed=derive_seed(seed, "residual", "null_sd"))
        scale = 1.0 / max(sd_c, 1e-12)
        if env.fu is not None:
            env.fu = np.asarray(env.fu, dtype=np.float64) * scale
            env.phi_sd = float(env.phi_sd) * scale
        else:
            env.phi_sd = float(env.phi_sd) / scale
        env.diagnostics = {
            **dict(env.diagnostics or {}),
            "phi_null": "logger_topk",
            "null_k": nk,
            "null_phi_sd_pre": float(sd_c),
            "null_scale": float(scale),
        }
        env.spec = {**env.spec, "phi_null": "logger_topk", "null_k": nk}
    elif phi_null == "logger_topk_center":
        nk = int(min(int(spec.get("null_k", 200)), nA))
        top = _clean_topk_indices(env.emb_x, env.emb_a, nk)
        env.null_topk = top  # retained for diagnostics; hard-null off because center set
        # mean φ on top-K per user (chunked)
        center = np.zeros(nU, dtype=np.float64)
        # temporarily clear null so raw φ is used for center estimate
        env.null_topk = None
        step = 256
        for u0 in range(0, nU, step):
            u1 = min(u0 + step, nU)
            us = np.arange(u0, u1, dtype=np.int64)
            # gather φ on each user's top-K via pairs
            uu = np.repeat(us, nk)
            aa = top[u0:u1].reshape(-1)
            phi = env._phi_pairs(uu, aa).reshape(u1 - u0, nk)
            center[u0:u1] = phi.mean(axis=1)
        env.phi_center_u = center
        env.null_topk = top
        # re-unit-sd after centering (sample catalog pairs)
        rng = np.random.default_rng(derive_seed(seed, "residual", "center_sd"))
        n_pairs = min(2_000_000, nU * nA)
        us = rng.integers(0, nU, size=n_pairs)
        a_s = rng.integers(0, nA, size=n_pairs)
        phi = env._phi_pairs(us, a_s)
        sd_c = float(np.sqrt(max(float(np.mean(np.square(phi))) - float(np.mean(phi)) ** 2, 0.0)))
        scale = 1.0 / max(sd_c, 1e-12)
        # scale factors AND center so subtraction stays consistent
        if env.fu is not None:
            env.fu = np.asarray(env.fu, dtype=np.float64) * scale
            env.phi_sd = float(env.phi_sd) * scale
        else:
            env.phi_sd = float(env.phi_sd) / scale
        env.phi_center_u = np.asarray(env.phi_center_u, dtype=np.float64) * scale
        env.diagnostics = {
            **dict(env.diagnostics or {}),
            "phi_null": "logger_topk_center",
            "null_k": nk,
            "center_abs_mean": float(np.mean(np.abs(center))),
            "center_phi_sd_pre": float(sd_c),
            "center_scale": float(scale),
        }
        env.spec = {**env.spec, "phi_null": "logger_topk_center", "null_k": nk}
    return env

def resolve_offset_prime(
    env: ResidualBanditEnv,
    users: np.ndarray,
    actions: np.ndarray,
    *,
    target_ctr: float = 0.05,
) -> float:
    """Set ``env.offset_prime`` so mean q* on the (users, actions) pairs equals ``target_ctr``."""
    from utils.representation_bias import _solve_b

    users = np.asarray(users, dtype=np.int64)
    actions = np.asarray(actions, dtype=np.int64)
    if actions.ndim == 2:
        users = np.repeat(users, actions.shape[1])
        actions = actions.reshape(-1)
    dots = np.einsum("ij,ij->i", env.emb_x[users], env.emb_a[actions], dtype=np.float64)
    phi = env._phi_pairs(users, actions) if env.residual_active else np.zeros_like(dots)
    zs = float(env.scale) * dots + float(env.gamma) * float(env.alpha) * phi
    b = _solve_b(zs, 1.0, float(target_ctr))
    env.offset_prime = float(b)
    return float(b)


def pl_under_perp_is_zero(
    X: np.ndarray,
    A: np.ndarray,
    *,
    seed: int = 0,
    m: int = 4,
    proj_tag: str = "default",
    taste_dim: int | None = None,
) -> float:
    """Relative sd of ⊥(DC(z2)); should be ~0. Used by unit tests."""
    X, A = _taste_slice(X, A, taste_dim)
    U, Y = _affine_design(X, A)
    t_u, t_a = _shared_proj_coords(X, A, seed=seed, m=m, proj_tag=proj_tag)
    scale_m = 1.0 / np.sqrt(m)
    fu = scale_m * t_u
    fa = t_a.copy()
    fu, fa, _ = _double_center_factors(fu, fa)
    _, _, _, diag = _perp_factored(fu, fa, U, Y)
    return float(diag["sd_perp"] / max(diag["sd_raw"], 1e-300))
