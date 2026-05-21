"""Training loop for one (model, dataset, seed, backbone) cell.

Single execution path — there is no `FAST_DRY_RUN` / simulated-results branch.
The legacy notebook had exactly this kind of toggle (see
`archive/legacy/scripts/build_great_one_notebook.py:599`) and it produced
fabricated publication tables; the entire fix project exists because of it.
Do not reintroduce one here.

Returns a `RunResult` dataclass that the caller serializes to
`results/<git_sha>/<config_hash>/run.json`. Every field below feeds a column in
the eventual figures, so leave them present even on failure paths.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..eval.metrics import compute_classification_metrics
from ..models.base import FusionModel


@dataclass
class TrainConfig:
    max_epochs: int = 10
    lr: float = 2.0e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    grad_clip: float = 1.0
    amp_dtype: str = "bfloat16"  # 'bfloat16' (A100) | 'float16' (older GPUs) | 'none'
    early_stop_patience: int = 3
    early_stop_metric: str = "accuracy"  # key into compute_classification_metrics output
    log_every_n_steps: int = 50


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    dev_loss: float
    dev_metrics: dict[str, float]
    gate_alpha: float | None
    grad_norm_total: float
    wall_clock_seconds: float


@dataclass
class RunResult:
    best_dev_metrics: dict[str, float]
    best_epoch: int
    final_dev_metrics: dict[str, float]
    history: list[EpochRecord] = field(default_factory=list)
    dev_predictions: list[int] = field(default_factory=list)
    dev_labels: list[int] = field(default_factory=list)
    wall_clock_seconds: float = 0.0


def _amp_dtype(name: str) -> torch.dtype | None:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name in ("none", "fp32", "float32"):
        return None
    raise ValueError(f"Unknown amp_dtype {name!r}")


def _total_grad_norm(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().norm(p=2).item() ** 2)
    return total**0.5


def _maybe_gate_alpha(model: FusionModel) -> float | None:
    """If the model exposes a learnable scalar `triadic_gate`, read it."""
    gate = getattr(model, "triadic_gate", None)
    if isinstance(gate, nn.Parameter):
        return float(gate.detach().item())
    return None


def train_one_run(
    model: FusionModel,
    train_loader: DataLoader,
    dev_loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
) -> RunResult:
    """Train `model` on `train_loader`, validate on `dev_loader`, return RunResult.

    Implements:
      - AdamW + linear warmup + linear decay (HuggingFace-style)
      - Optional bf16/fp16 autocast
      - Gradient clipping
      - Per-epoch dev metric computation
      - Early stopping on `config.early_stop_metric` (higher = better)
      - Best-checkpoint state_dict retained in memory (caller decides whether to write)

    The result includes per-epoch wall-clock, train/dev loss, dev metrics, gate-α
    (if the model has one), and total grad-norm — all signals the figures notebook
    will plot from `results/`.
    """
    model = model.to(device)
    amp_dtype = _amp_dtype(config.amp_dtype)
    autocast_enabled = amp_dtype is not None and device.type == "cuda"
    # GradScaler is only needed for fp16; bf16 does not require dynamic loss scaling.
    use_scaler = autocast_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    num_train_steps = max(1, config.max_epochs * len(train_loader))
    num_warmup_steps = max(1, int(config.warmup_ratio * num_train_steps))

    def lr_lambda(step: int) -> float:
        if step < num_warmup_steps:
            return float(step) / float(num_warmup_steps)
        progress = (step - num_warmup_steps) / max(1, num_train_steps - num_warmup_steps)
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    criterion = nn.CrossEntropyLoss()

    best_metric = -float("inf")
    best_epoch = -1
    best_state: dict[str, Any] | None = None
    epochs_since_improvement = 0
    history: list[EpochRecord] = []
    start_wall = time.time()
    step_counter = 0

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        epoch_loss_total = 0.0
        epoch_examples = 0
        epoch_start = time.time()

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            ctx = torch.amp.autocast("cuda", dtype=amp_dtype, enabled=autocast_enabled)
            with ctx:
                logits, _ = model(input_ids, attention_mask)
                loss = criterion(logits, labels)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
            scheduler.step()

            epoch_loss_total += float(loss.item()) * input_ids.size(0)
            epoch_examples += input_ids.size(0)
            step_counter += 1

        train_loss = epoch_loss_total / max(1, epoch_examples)
        grad_norm = _total_grad_norm(model)

        # Validation
        dev_loss, dev_metrics, dev_preds, dev_labels = _evaluate(
            model, dev_loader, criterion, device, autocast_enabled, amp_dtype
        )
        gate_alpha = _maybe_gate_alpha(model)
        wall = time.time() - epoch_start
        history.append(
            EpochRecord(
                epoch=epoch,
                train_loss=train_loss,
                dev_loss=dev_loss,
                dev_metrics=dev_metrics,
                gate_alpha=gate_alpha,
                grad_norm_total=grad_norm,
                wall_clock_seconds=wall,
            )
        )

        current = dev_metrics[config.early_stop_metric]
        if current > best_metric:
            best_metric = current
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_dev_preds = list(dev_preds)
            best_dev_labels = list(dev_labels)
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= config.early_stop_patience:
                break

    # Restore best weights so any post-training diagnostics (CKA, SVD) see the
    # checkpoint we are actually reporting.
    if best_state is not None:
        model.load_state_dict(best_state)

    return RunResult(
        best_dev_metrics=history[best_epoch - 1].dev_metrics if best_epoch > 0 else history[-1].dev_metrics,
        best_epoch=best_epoch if best_epoch > 0 else len(history),
        final_dev_metrics=history[-1].dev_metrics,
        history=history,
        dev_predictions=best_dev_preds if best_state is not None else [],
        dev_labels=best_dev_labels if best_state is not None else [],
        wall_clock_seconds=time.time() - start_wall,
    )


@torch.no_grad()
def _evaluate(
    model: FusionModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    autocast_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> tuple[float, dict[str, float], list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype, enabled=autocast_enabled)
        with ctx:
            logits, _ = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
        total_loss += float(loss.item()) * input_ids.size(0)
        total_examples += input_ids.size(0)
        preds = torch.argmax(logits, dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().tolist())

    dev_loss = total_loss / max(1, total_examples)
    dev_metrics = compute_classification_metrics(all_preds, all_labels)
    return dev_loss, dev_metrics, all_preds, all_labels
