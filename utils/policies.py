from __future__ import annotations
import os

import numpy as np
import torch
from tqdm import tqdm

from utils.chunk_progress import iter_action_blocks


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


# Action sampling device. OPC_SAMPLER_DEVICE: auto (default: CUDA if available) | cpu.
# Both run the same inverse-CDF sampler on the same numpy uniforms, so samples do not
# depend on the device; the GPU is only faster.
SAMPLER_DEVICE_ENV = "OPC_SAMPLER_DEVICE"
SAMPLER_BLOCK_CELLS = 8 * 1024 * 1024


def _sampler_device():
    if os.environ.get(SAMPLER_DEVICE_ENV, "auto").strip().lower() == "cpu":
        return None
    if not torch.cuda.is_available():
        return None
    gpu = int(os.environ.get("OPC_WORKER_GPU", "0"))
    if gpu < 0 or gpu >= torch.cuda.device_count():
        gpu = 0
    return torch.device(f"cuda:{gpu}")


def _sample_categorical_rows(probs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0  # prevents rare j==A edge case
    r = rng.random(size=probs.shape[0])[:, None]
    j = (cdf < r).sum(axis=1)
    p_chosen = probs[np.arange(probs.shape[0]), j]
    return j.astype(np.int64), p_chosen.astype(np.float64)


def _logsumexp_action_chunks(
    user_emb_block: np.ndarray,
    item_emb: np.ndarray,
    temperature: float,
    action_chunk: int,
) -> np.ndarray:
    """Per-row logsumexp over all items; peak (n_rows, action_chunk)."""
    pt = max(float(temperature), 1e-8)
    n_rows = int(user_emb_block.shape[0])
    n_items = int(item_emb.shape[0])
    acc = np.full(n_rows, -np.inf, dtype=np.float64)
    for a0, a1 in iter_action_blocks(
        n_items,
        action_chunk,
        desc="logsumexp pi",
        n_rows=n_rows,
    ):
        logits = (user_emb_block @ item_emb[a0:a1].T) / pt
        m = logits.max(axis=1)
        s = np.exp(logits - m[:, None]).sum(axis=1)
        acc = np.logaddexp(acc, m + np.log(s + 1e-300))
    return acc


class Policy:
    """
    Exact full-softmax dot-product policy over ALL items:
      logits(u,a) = (user_emb[u] · item_emb[a]) / temperature

    Chunked on users and items; peak matrix (user_chunk, action_chunk).
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        user_emb: np.ndarray | None = None,
        item_emb: np.ndarray | None = None,
        emb_dim: int = 1,
        temperature: float = 1.0,
        user_chunk: int = 5000,
        action_chunk: int = 5000,
        rng: np.random.Generator | None = None,
        uniform_mix: float = 0.0,
        candidate_idx: np.ndarray | None = None,
    ):
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.emb_dim = int(emb_dim)
        self.temperature = float(temperature)
        self.user_chunk = int(user_chunk)
        self.action_chunk = int(action_chunk)
        self.rng = np.random.default_rng(np.random.randint(0, 2**31 - 1)) if rng is None else rng
        self.uniform_mix = float(np.clip(uniform_mix, 0.0, 1.0))
        self.candidate_idx = None
        if candidate_idx is not None:
            c = np.asarray(candidate_idx, dtype=np.int64)
            if c.ndim != 2 or c.shape[0] != self.n_users:
                raise ValueError(f"candidate_idx must be (n_users, K), got {c.shape}")
            self.candidate_idx = c

        self.set_embeddings(user_emb=user_emb, item_emb=item_emb)

    def set_embeddings(self, user_emb: np.ndarray | None, item_emb: np.ndarray | None) -> None:
        if user_emb is None:
            user_emb = self.rng.normal(size=(self.n_users, self.emb_dim)).astype(np.float32)
        else:
            user_emb = np.asarray(user_emb, dtype=np.float32)
            assert user_emb.shape[0] == self.n_users, "user_emb first dim must be n_users"

        if item_emb is None:
            item_emb = self.rng.normal(size=(self.n_items, self.emb_dim)).astype(np.float32)
        else:
            item_emb = np.asarray(item_emb, dtype=np.float32)
            assert item_emb.shape[0] == self.n_items, "item_emb first dim must be n_items"

        assert user_emb.ndim == 2 and item_emb.ndim == 2, "embeddings must be 2D arrays"
        assert user_emb.shape[1] == item_emb.shape[1], "user_emb dim must match item_emb dim"

        self.user_emb = user_emb
        self.item_emb = item_emb

    def _probs_block(self, users_block: np.ndarray) -> np.ndarray:
        """Softmax probs over ALL items for users_block (rows sum to 1).

        Logits are filled in action chunks, then normalized once over the full row
        (the same operations as ``_softmax_rows`` when the catalog is a single chunk).
        """
        u = self.user_emb[users_block]
        n_rows = int(u.shape[0])
        n_items = self.n_items
        ac = self.action_chunk
        pt = max(self.temperature, 1e-8)
        out = np.zeros((n_rows, n_items), dtype=np.float64)
        for a0, a1 in iter_action_blocks(
            n_items,
            ac,
            desc="policy probs block",
            n_rows=n_rows,
        ):
            out[:, a0:a1] = (u @ self.item_emb[a0:a1].T).astype(np.float64) / pt
        out -= out.max(axis=1, keepdims=True)
        np.exp(out, out=out)
        out /= out.sum(axis=1, keepdims=True)
        return out

    def sample_actions(self, users: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact categorical sample of one action per row, with its pscore.

        Inverse CDF: one uniform per row from ``self.rng`` (numpy) against the float64
        cumulative mixture ``(1-α)·softmax + α/|A|``. The random stream and the float64
        math are the same on CPU and GPU, so a given rng yields the same actions on any
        machine; the device (``OPC_SAMPLER_DEVICE``) only changes speed.
        """
        users = np.asarray(users, dtype=np.int64)
        n = users.shape[0]
        uniforms = self.rng.random(n)
        actions_out = np.empty(n, dtype=np.int64)
        p_out = np.empty(n, dtype=np.float64)
        if n == 0:
            return actions_out, p_out
        if self.candidate_idx is not None:
            return self._sample_actions_topk(users, uniforms)
        pt = max(self.temperature, 1e-8)
        alpha = float(self.uniform_mix)
        rows = max(1, SAMPLER_BLOCK_CELLS // max(1, self.n_items))
        device = _sampler_device()
        if device is None:
            item_t = self.item_emb.astype(np.float64).T
            for s in range(0, n, rows):
                e = min(n, s + rows)
                probs = self.user_emb[users[s:e]].astype(np.float64) @ item_t
                probs /= pt
                probs -= probs.max(axis=1, keepdims=True)
                np.exp(probs, out=probs)
                probs /= probs.sum(axis=1, keepdims=True)
                if alpha > 0.0:
                    probs *= 1.0 - alpha
                    probs += alpha / float(self.n_items)
                cdf = np.cumsum(probs, axis=1)
                target = uniforms[s:e] * cdf[:, -1]
                a = np.minimum((cdf <= target[:, None]).sum(axis=1), self.n_items - 1)
                actions_out[s:e] = a
                p_out[s:e] = probs[np.arange(e - s), a]
            return actions_out, p_out
        return self._sample_actions_torch(users, uniforms, device, rows)

    def _sample_actions_topk(self, users: np.ndarray, uniforms: np.ndarray):
        """Softmax + sample only over ``candidate_idx[u]`` (K ≪ n_items)."""
        n = users.shape[0]
        actions_out = np.empty(n, dtype=np.int64)
        p_out = np.empty(n, dtype=np.float64)
        pt = max(self.temperature, 1e-8)
        alpha = float(self.uniform_mix)
        cand_all = self.candidate_idx
        k = int(cand_all.shape[1])
        rows = max(1, SAMPLER_BLOCK_CELLS // max(1, k))
        for s in range(0, n, rows):
            e = min(n, s + rows)
            ub = users[s:e]
            c = cand_all[ub]  # (b, K)
            u = self.user_emb[ub].astype(np.float64)
            # gather item emb: (b, K, d)
            ia = self.item_emb[c].astype(np.float64)
            logits = (u[:, None, :] * ia).sum(axis=2) / pt
            logits -= logits.max(axis=1, keepdims=True)
            np.exp(logits, out=logits)
            logits /= logits.sum(axis=1, keepdims=True)
            if alpha > 0.0:
                logits *= 1.0 - alpha
                logits += alpha / float(k)
            cdf = np.cumsum(logits, axis=1)
            target = uniforms[s:e] * cdf[:, -1]
            j = np.minimum((cdf <= target[:, None]).sum(axis=1), k - 1)
            b = np.arange(e - s)
            actions_out[s:e] = c[b, j]
            p_out[s:e] = logits[b, j]
        return actions_out, p_out

    @torch.no_grad()
    def _sample_actions_torch(self, users, uniforms, device, rows):
        """GPU twin of the numpy path in ``sample_actions`` (same float64 math and uniforms)."""
        n = users.shape[0]
        pt = max(self.temperature, 1e-8)
        alpha = float(self.uniform_mix)
        actions_out = np.empty(n, dtype=np.int64)
        p_out = np.empty(n, dtype=np.float64)
        try:
            item_t = torch.as_tensor(self.item_emb, device=device, dtype=torch.float64).T.contiguous()
            for s in range(0, n, rows):
                e = min(n, s + rows)
                u = torch.as_tensor(self.user_emb[users[s:e]], device=device, dtype=torch.float64)
                probs = (u @ item_t).div_(pt)
                probs -= probs.max(dim=1, keepdim=True).values
                probs.exp_()
                probs /= probs.sum(dim=1, keepdim=True)
                if alpha > 0.0:
                    probs.mul_(1.0 - alpha).add_(alpha / float(self.n_items))
                cdf = torch.cumsum(probs, dim=1)
                target = torch.as_tensor(uniforms[s:e], device=device, dtype=torch.float64) * cdf[:, -1]
                a = torch.searchsorted(cdf, target[:, None], right=True).clamp_(max=self.n_items - 1)
                actions_out[s:e] = a[:, 0].cpu().numpy()
                p_out[s:e] = probs.gather(1, a)[:, 0].cpu().numpy()
                del probs, cdf, a, u
        finally:
            item_t = None
            torch.cuda.empty_cache()
        return actions_out, p_out

    def prob_actions(self, users: np.ndarray, actions: np.ndarray) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64)
        actions = np.asarray(actions, dtype=np.int64)
        assert users.shape == actions.shape, "users/actions must be same shape"
        n = users.shape[0]
        out = np.empty(n, dtype=np.float64)
        pt = max(self.temperature, 1e-8)
        alpha = float(self.uniform_mix)

        for start in range(0, n, self.user_chunk):
            end = min(start + self.user_chunk, n)
            ub = users[start:end]
            ab = actions[start:end]
            u_emb = self.user_emb[ub]
            log_denom = _logsumexp_action_chunks(
                u_emb, self.item_emb, pt, self.action_chunk
            )
            logit_a = np.empty(end - start, dtype=np.float64)
            for a0 in range(0, self.n_items, self.action_chunk):
                a1 = min(self.n_items, a0 + self.action_chunk)
                mask = (ab >= a0) & (ab < a1)
                if not np.any(mask):
                    continue
                logits = (u_emb[mask] @ self.item_emb[a0:a1].T) / pt
                loc = (ab[mask] - a0).astype(np.int64)
                logit_a[np.where(mask)[0]] = logits[np.arange(mask.sum()), loc]
            soft = np.exp(logit_a - log_denom)
            if alpha > 0.0:
                soft = (1.0 - alpha) * soft + alpha / float(self.n_items)
            out[start:end] = soft

        return out


class MixturePolicy:
    """
    Exact stable mixture:
      pi_mix(a|u) = w0*pi0(a|u) + wN*piN(a|u) + wO*piO(a|u)

    Sampling chooses a component then samples from it.
    prob_actions is exact weighted sum.
    """

    def __init__(
        self,
        p0: Policy,
        pN: Policy,
        pO: Policy,
        w0: float,
        wN: float,
        wO: float,
        rng: np.random.Generator | None = None,
    ):
        w = np.array([w0, wN, wO], dtype=np.float64)
        assert np.all(w >= 0), "weights must be nonnegative"
        s = w.sum()
        assert s > 0, "weights must sum to > 0"
        w /= s
        self.w0, self.wN, self.wO = float(w[0]), float(w[1]), float(w[2])
        self.p0, self.pN, self.pO = p0, pN, pO
        self.rng = np.random.default_rng(np.random.randint(0, 2**31 - 1)) if rng is None else rng

    def sample_actions(self, users: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        users = np.asarray(users, dtype=np.int64)
        n = users.shape[0]
        comp = self.rng.choice(3, size=n, p=[self.w0, self.wN, self.wO])

        actions = np.empty(n, dtype=np.int64)

        m0 = comp == 0
        mN = comp == 1
        mO = comp == 2

        if m0.any():
            actions[m0], _ = self.p0.sample_actions(users[m0])
        if mN.any():
            actions[mN], _ = self.pN.sample_actions(users[mN])
        if mO.any():
            actions[mO], _ = self.pO.sample_actions(users[mO])

        p = self.prob_actions(users, actions)
        return actions, p

    def prob_actions(self, users: np.ndarray, actions: np.ndarray) -> np.ndarray:
        users = np.asarray(users, dtype=np.int64)
        actions = np.asarray(actions, dtype=np.int64)
        p0 = self.p0.prob_actions(users, actions)
        pN = self.pN.prob_actions(users, actions)
        pO = self.pO.prob_actions(users, actions)
        return self.w0 * p0 + self.wN * pN + self.wO * pO


def generate_policies(
    num_policies: int,
    base_policy: Policy,
    oracle_policy: Policy,
    noise_policy: Policy,
    use_random: bool = True,
    use_oracle: bool = True,
    jaws: bool = False,
    seed: int = 12345,
) -> list[MixturePolicy]:
    rng = np.random.default_rng(seed)
    policies: list[MixturePolicy] = []

    for _ in range(int(num_policies)):
        alpha = float(rng.uniform(0, 1)) * (1.0 if use_random else 0.0)
        beta = float(rng.uniform(0, 1 - alpha)) * (1.0 if use_oracle else 0.0)

        if jaws:
            p = float(rng.uniform(0, 1))
            if p > 0.5:
                beta = 0.0
            else:
                alpha = 0.0
                beta = float(rng.uniform(0, 1))

        w0 = 1.0 - alpha - beta
        wN = alpha
        wO = beta

        policies.append(MixturePolicy(base_policy, noise_policy, oracle_policy, w0, wN, wO, rng=rng))

    return policies
