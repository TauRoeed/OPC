import warnings

warnings.filterwarnings("ignore")
import sys

sys.path.append("/code")

import torch
import torch.optim as optim
import scipy
from sklearn.utils import check_random_state

from models.custom_losses import sndr_r_hat

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

torch.backends.cudnn.benchmark = torch.cuda.is_available()
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")

random_state = 12345
random_ = check_random_state(random_state)

# Set True only when debugging; `.item()` syncs the device.
CHECK_POLICY_NAN = False


def calc_estimated_policy_rewards(
    pscore, scores, policy_prob, original_policy_rewards, original_policy_actions
):
    """Per-row SNDR value estimates (same estimator as Optuna validation)."""
    n = original_policy_actions.shape[0]
    idx = torch.arange(n, device=policy_prob.device)

    pi_e_at_position = policy_prob[idx, original_policy_actions].squeeze()
    iw = (pi_e_at_position / pscore).detach()
    q_hat_at_position = scores[idx, original_policy_actions].squeeze()
    dm_reward = (scores * policy_prob.detach()).sum(dim=1)
    return sndr_r_hat(iw, original_policy_rewards, q_hat_at_position, dm_reward)


def _set_optimizer_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def train(
    model,
    train_loader,
    scores_all,
    criterion,
    num_epochs=1,
    lr=1e-4,
    lr_decay=1.0,
    device="cpu",
    log_gpu=False,
    optimizer=None,
    check_nan: bool = CHECK_POLICY_NAN,
    weight_decay: float = 0.0,
):
    """Train ``num_epochs`` with one Adam (momentum preserved across epochs). ``weight_decay`` > 0 uses AdamW
    instead: decoupled decay of every trained parameter toward 0 (for the policy, toward the logger)."""
    model.to(device).train()
    if hasattr(criterion, "to"):
        criterion = criterion.to(device)

    if torch.cuda.is_available():
        assert next(model.parameters()).is_cuda, "Model is on CPU!"

    if optimizer is None:
        if float(weight_decay) > 0.0:
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=float(weight_decay))
        else:
            optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        _set_optimizer_lr(optimizer, lr)

    current_lr = float(lr)
    for epoch in range(num_epochs):
        if epoch > 0:
            current_lr *= float(lr_decay)
            _set_optimizer_lr(optimizer, current_lr)
        if getattr(criterion, "needs_global_normalizer", False):  # SNDR with --sn-scope global
            criterion.set_global_normalizer(full_data_mean_weight(model, train_loader.dataset, criterion, device))
        if getattr(criterion, "needs_sn_constants", False):  # SNDR with --sn-scope exact
            criterion.set_sn_constants(*full_data_sn_constants(model, train_loader.dataset, scores_all, criterion, device))

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        run_train_loop(
            model,
            train_loader,
            optimizer,
            scores_all,
            criterion,
            device=device,
            check_nan=check_nan,
        )

        if log_gpu and torch.cuda.is_available():
            torch.cuda.synchronize()
            print(
                f"[epoch {epoch + 1}/{num_epochs}] "
                f"alloc={torch.cuda.memory_allocated() / 1024 ** 2:.0f}MB "
                f"peak={torch.cuda.max_memory_allocated() / 1024 ** 2:.0f}MB",
                flush=True,
            )

    return optimizer


def freeze_click_bias(model) -> None:
    """Stop gradients into ``model.click_bias`` (NLL→DR hybrid: freeze after NLL phase)."""
    bias = getattr(model, "click_bias", None)
    if bias is not None and hasattr(bias, "requires_grad_"):
        bias.requires_grad_(False)


def split_hybrid_epochs(num_epochs: int, nll_frac: float) -> tuple[int, int]:
    """Split ``num_epochs`` into (nll_epochs, dr_epochs) for sequential hybrid training.

    ``nll_frac`` in [0, 1]: fraction of epochs spent on logged NLL before switching to DR.
    """
    e = int(num_epochs)
    if e < 0:
        raise ValueError(f"num_epochs must be >= 0, got {num_epochs}")
    f = float(nll_frac)
    if not (0.0 <= f <= 1.0) or f != f:  # NaN check
        raise ValueError(f"nll_frac must be in [0, 1], got {nll_frac}")
    epochs_a = int(round(f * e))
    epochs_a = min(max(epochs_a, 0), e)
    return epochs_a, e - epochs_a


def train_hybrid_seq(
    model,
    train_loader,
    scores_all,
    criterion_nll,
    criterion_dr,
    num_epochs=1,
    nll_frac: float = 0.5,
    lr=1e-4,
    lr_decay=1.0,
    device="cpu",
    log_gpu=False,
    check_nan: bool = CHECK_POLICY_NAN,
    weight_decay: float = 0.0,
):
    """NLL for ``round(nll_frac * epochs)``, freeze click bias, then raw/DR for the rest (one Adam)."""
    epochs_a, epochs_b = split_hybrid_epochs(num_epochs, nll_frac)
    optimizer = None
    if epochs_a > 0:
        optimizer = train(
            model, train_loader, scores_all, criterion_nll,
            num_epochs=epochs_a, lr=lr, lr_decay=lr_decay, device=device,
            log_gpu=log_gpu, optimizer=None, check_nan=check_nan, weight_decay=weight_decay,
        )
        freeze_click_bias(model)
    if epochs_b > 0:
        # Continue Adam state when phase A ran; fresh Adam if f=0 (pure DR with click-bias init).
        if optimizer is None:
            optimizer = train(
                model, train_loader, scores_all, criterion_dr,
                num_epochs=epochs_b, lr=lr, lr_decay=lr_decay, device=device,
                log_gpu=log_gpu, optimizer=None, check_nan=check_nan, weight_decay=weight_decay,
            )
        else:
            # Decay already applied inside phase A; keep current lr and continue decaying per epoch.
            cur_lr = float(optimizer.param_groups[0]["lr"])
            optimizer = train(
                model, train_loader, scores_all, criterion_dr,
                num_epochs=epochs_b, lr=cur_lr, lr_decay=lr_decay, device=device,
                log_gpu=log_gpu, optimizer=optimizer, check_nan=check_nan, weight_decay=weight_decay,
            )
            freeze_click_bias(model)  # no-op if already frozen; keeps f=0 path consistent if bias exists
    elif epochs_a > 0:
        freeze_click_bias(model)
    return optimizer


def train_hybrid_seq_adapt(
    model,
    train_loader,
    scores_all,
    criterion_nll,
    criterion_dr,
    val_nll_fn,
    num_epochs=1,
    *,
    patience: int = 2,
    f_min: float = 0.25,
    f_max: float = 0.75,
    lr=1e-4,
    lr_decay=1.0,
    device="cpu",
    log_gpu=False,
    check_nan: bool = CHECK_POLICY_NAN,
    weight_decay: float = 0.0,
) -> tuple[object, float]:
    """NLL→DR with a val-NLL plateau switch (data-driven ``f``).

    Train NLL epoch-by-epoch. After at least ``round(f_min·E)`` NLL epochs, switch when
    validation NLL has not improved for ``patience`` epochs (or at ``round(f_max·E)``).
    Then freeze click bias and finish with DR on the remaining epochs (same Adam).

    Returns ``(optimizer, realized_nll_frac)`` with ``realized_nll_frac = epochs_nll / E``.
    """
    e = int(num_epochs)
    if e < 0:
        raise ValueError(f"num_epochs must be >= 0, got {num_epochs}")
    if not callable(val_nll_fn):
        raise TypeError("val_nll_fn must be callable")
    pat = int(patience)
    if pat < 1:
        raise ValueError(f"patience must be >= 1, got {patience}")
    for name, f in (("f_min", f_min), ("f_max", f_max)):
        fv = float(f)
        if not (0.0 <= fv <= 1.0) or fv != fv:
            raise ValueError(f"{name} must be in [0, 1], got {f}")
    if float(f_min) > float(f_max):
        raise ValueError(f"f_min ({f_min}) > f_max ({f_max})")

    if e == 0:
        return None, 0.0

    min_a = int(round(float(f_min) * e))
    max_a = int(round(float(f_max) * e))
    min_a = min(max(min_a, 0), e)
    max_a = min(max(max_a, min_a), e)

    # Match ``train(..., num_epochs=E)``: epoch 0 at ``lr``, then ×lr_decay before each later epoch.
    # Decay only when another NLL epoch will run, so DR resumes at lr·d^(A-1) like fixed hybrid.
    optimizer = None
    cur_lr = float(lr)
    best_val = float("inf")
    stall = 0
    epochs_a = 0
    for _ in range(max_a):
        optimizer = train(
            model, train_loader, scores_all, criterion_nll,
            num_epochs=1, lr=cur_lr, lr_decay=1.0, device=device,
            log_gpu=log_gpu, optimizer=optimizer, check_nan=check_nan, weight_decay=weight_decay,
        )
        epochs_a += 1
        v = float(val_nll_fn())
        if not (v == v):  # NaN
            stall += 1
        elif v + 1e-12 < best_val:
            best_val = v
            stall = 0
        else:
            stall += 1
        if epochs_a >= min_a and stall >= pat:
            break
        cur_lr *= float(lr_decay)
        _set_optimizer_lr(optimizer, cur_lr)

    freeze_click_bias(model)
    epochs_b = e - epochs_a
    if epochs_b > 0:
        optimizer = train(
            model, train_loader, scores_all, criterion_dr,
            num_epochs=epochs_b, lr=cur_lr, lr_decay=lr_decay, device=device,
            log_gpu=log_gpu, optimizer=optimizer, check_nan=check_nan, weight_decay=weight_decay,
        )
    realized = float(epochs_a) / float(e)
    return optimizer, realized


@torch.no_grad()
def full_data_mean_weight(model, dataset, criterion, device, *, cells: int = 32 * 1024 * 1024) -> float:
    """Mean transformed importance weight over all training rows under the model's current policy.
    ``--sn-scope global`` computes it at the start of every epoch and holds it fixed for the whole
    epoch: a number, so no gradient flows through it, and stale after the epoch's first step. Rows are
    read in fixed chunks in row order (no DataLoader, so the training shuffle is untouched), in eval mode."""
    was_training = model.training
    model.eval()
    try:
        n = len(dataset)
        n_actions = int(getattr(model, "actions").numel()) if hasattr(model, "actions") else 1
        step = max(1, int(cells) // max(1, n_actions))
        total = 0.0
        for s in range(0, n, step):
            users = dataset.user_idx[s : s + step].to(device)
            actions = dataset.action_idx[s : s + step].to(device)
            pscore = dataset.pscore[s : s + step].to(device)
            prob = model(users)
            if prob.dim() == 3:
                prob = prob.squeeze(-1)
            pi_a = prob[torch.arange(users.shape[0], device=prob.device), actions]
            iw, _ = criterion._prepare_iw(pi_a, pscore)
            total += float(iw.double().sum())
        return total / max(n, 1)
    finally:
        model.train(was_training)


@torch.no_grad()
def full_data_sn_constants(model, dataset, scores_all, criterion, device, *, cells: int = 32 * 1024 * 1024):
    """(S, N) of the exact SNDR objective over all training rows under the model's current policy:
    S = mean g(w) and N = mean g(w) (r - q_hat(x, a)), with the q_hat the training loss uses
    (``scores_all``, cross-fitted when it is). ``--sn-scope exact`` refreshes them at the start of every
    epoch. Rows are read in fixed chunks in row order (the training shuffle is untouched), in eval mode."""
    was_training = model.training
    model.eval()
    try:
        n = len(dataset)
        n_actions = int(getattr(model, "actions").numel()) if hasattr(model, "actions") else 1
        step = max(1, int(cells) // max(1, n_actions))
        s_sum = n_sum = 0.0
        for s in range(0, n, step):
            users = dataset.user_idx[s : s + step].to(device)
            actions = dataset.action_idx[s : s + step].to(device)
            pscore = dataset.pscore[s : s + step].to(device)
            rewards = dataset.rewards[s : s + step].to(device)
            prob = model(users)
            if prob.dim() == 3:
                prob = prob.squeeze(-1)
            rows = torch.arange(users.shape[0], device=prob.device)
            iw, _ = criterion._prepare_iw(prob[rows, actions], pscore)
            q = scores_all[users.long()]
            if q.dim() == 3:
                q = q.squeeze(-1)
            q_a = q[rows.to(q.device), actions.to(q.device)].to(iw.device)
            iw = iw.double()
            s_sum += float(iw.sum())
            n_sum += float((iw * (rewards.double() - q_a.double())).sum())
        return s_sum / max(n, 1), n_sum / max(n, 1)
    finally:
        model.train(was_training)


def minibatch_loss(criterion, pscore, scores, policy, rewards, actions, nominal_batch_size=None,
                   click_logits=None):
    """One minibatch's training loss.

    A per-example additive loss (``criterion.per_example_additive``: a mean of per-row terms) is
    scaled by rows / ``nominal_batch_size`` on a short batch (the DataLoader's final batch when the
    row count is not a multiple of the batch size), so every row carries weight 1 / nominal in every
    epoch: summed over an epoch at fixed parameters, the minibatch gradients equal (n / nominal) times
    the full-data gradient. Without it, the final batch's mean would count as much as a full batch's
    and upweight its rows by nominal / rows. Full batches are unchanged. A loss defined per minibatch
    (legacy SNDR, the CRM variance penalty) keeps one equal-weight mean per batch."""
    if getattr(criterion, "needs_click_logits", False):
        loss = criterion(pscore, scores, policy, rewards, actions, click_logits=click_logits)
    else:
        loss = criterion(pscore, scores, policy, rewards, actions)
    rows = int(actions.shape[0])
    if nominal_batch_size and rows != int(nominal_batch_size) and getattr(criterion, "per_example_additive", False):
        loss = loss * (rows / float(nominal_batch_size))
    return loss


def run_train_loop(
    model,
    train_loader,
    optimizer,
    scores_all,
    criterion,
    device="cpu",
    check_nan: bool = CHECK_POLICY_NAN,
):
    model.train()
    if torch.cuda.is_available():
        assert next(model.parameters()).is_cuda, "Model is on CPU!"

    needs_qhat = bool(getattr(criterion, "needs_qhat", True))
    nominal_batch_size = getattr(train_loader, "batch_size", None)

    for step, (user_idx, action_idx, rewards, pscore) in enumerate(train_loader, 1):
        user_idx = user_idx.to(device, non_blocking=True)
        action_idx = action_idx.to(device, non_blocking=True)
        rewards = rewards.to(device, non_blocking=True)
        pscore = pscore.to(device, non_blocking=True)

        policy = model(user_idx)
        if policy.dim() == 3 and policy.shape[-1] == 1:
            policy = policy.squeeze(-1)

        if check_nan and torch.isnan(policy).any().item():
            print(f"NaN in policy : (, step {step})")
            break

        if needs_qhat:
            scores = scores_all[user_idx.long()]
            if scores.dim() == 3 and scores.shape[-1] == 1:
                scores = scores.squeeze(-1)
            if scores.shape[-1] != policy.shape[-1]:
                raise RuntimeError(
                    f"scores/policy action dim mismatch: scores {tuple(scores.shape)} "
                    f"vs policy {tuple(policy.shape)} (check regression catalog n_actions)"
                )
        else:
            scores = None
        click_logits = None
        if getattr(criterion, "needs_click_logits", False):
            click_logits = model.click_logits(user_idx)

        optimizer.zero_grad(set_to_none=True)
        loss = minibatch_loss(criterion, pscore, scores, policy, rewards, action_idx, nominal_batch_size,
                              click_logits=click_logits)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0, error_if_nonfinite=True
        )
        optimizer.step()


def validation_loop(model, val_loader, scores_all, device="cpu"):
    """Full-split conservative CI: mean(DR) - t_{0.975,n-1} * se (not batch-averaged)."""
    model.to(device).eval()
    if torch.cuda.is_available():
        assert next(model.parameters()).is_cuda

    row_values = []

    with torch.no_grad():
        for user_idx, action_idx, rewards, pscore in val_loader:
            user_idx = user_idx.to(device, non_blocking=True)
            action_idx = action_idx.to(device, non_blocking=True)
            rewards = rewards.to(device, non_blocking=True)
            pscore = pscore.to(device, non_blocking=True)
            policy = model(user_idx)
            if policy.dim() == 3 and policy.shape[-1] == 1:
                policy = policy.squeeze(-1)

            scores = scores_all[user_idx.long()]
            row_values.append(
                calc_estimated_policy_rewards(
                    pscore, scores, policy, rewards, action_idx.long()
                )
            )

    r_hat = torch.cat(row_values)
    n = max(int(r_hat.numel()), 2)
    mean = float(r_hat.mean().item())
    se = float(r_hat.std(unbiased=True).item() / (n**0.5))
    tcrit = float(scipy.stats.t.ppf(0.975, n - 1))
    return dict(value=mean - tcrit * se, variance=float(r_hat.std(unbiased=True).item()))
