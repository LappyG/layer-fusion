"""GLUE data loaders for SST-2, MRPC, QNLI, RTE, MNLI.

Uses Hugging Face `datasets` to fetch the GLUE benchmark and tokenizes with
the backbone's own tokenizer. No simulated/mock fallback — if the network
is unavailable the call will raise and the training run aborts (this is
intentional; the legacy notebook silently fell back to a mock dataset which
is exactly the kind of failure we are removing from this project).
"""

from __future__ import annotations

from dataclasses import dataclass

from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding, PreTrainedTokenizerBase

GLUE_TEXT_COLUMNS: dict[str, tuple[str, str | None]] = {
    "sst2": ("sentence", None),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "rte": ("sentence1", "sentence2"),
    "mnli": ("premise", "hypothesis"),
}

# MNLI ships a single train set with two validation splits (matched, mismatched).
GLUE_VAL_SPLIT: dict[str, str] = {
    "sst2": "validation",
    "mrpc": "validation",
    "qnli": "validation",
    "rte": "validation",
    "mnli": "validation_matched",
    "mnli_mm": "validation_mismatched",
}

GLUE_NUM_CLASSES: dict[str, int] = {
    "sst2": 2,
    "mrpc": 2,
    "qnli": 2,
    "rte": 2,
    "mnli": 3,
    "mnli_mm": 3,
}


@dataclass(frozen=True)
class GlueLoaders:
    train: DataLoader
    dev: DataLoader
    tokenizer: PreTrainedTokenizerBase
    num_classes: int


def _resolve_glue_split(name: str) -> tuple[str, str]:
    """Return (load_dataset key, dev split key) for a logical dataset name."""
    if name == "mnli_mm":
        return "mnli", "validation_mismatched"
    return name, GLUE_VAL_SPLIT[name]


def build_glue_loaders(
    dataset_name: str,
    backbone_name: str,
    batch_size: int = 32,
    max_length: int = 128,
    num_workers: int = 2,
    pin_memory: bool = True,
    subset_train: int | None = None,
    subset_dev: int | None = None,
    seed: int = 42,
) -> GlueLoaders:
    """Build train + dev DataLoaders for a GLUE split.

    `subset_train` / `subset_dev` are intended ONLY for `make smoke` — they limit
    the loaders to a small number of shuffled examples so the smoke test runs
    in seconds. Real experiments must pass None.
    """
    if dataset_name not in GLUE_TEXT_COLUMNS:
        raise ValueError(
            f"Unknown GLUE dataset {dataset_name!r}. Known: {sorted(GLUE_TEXT_COLUMNS)} + 'mnli_mm'."
        )
    load_key, dev_split = _resolve_glue_split(dataset_name)
    col1, col2 = GLUE_TEXT_COLUMNS[load_key]
    num_classes = GLUE_NUM_CLASSES[dataset_name]

    raw: DatasetDict = load_dataset("glue", load_key)
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)

    def tokenize(batch):
        if col2 is None:
            return tokenizer(batch[col1], truncation=True, max_length=max_length)
        return tokenizer(batch[col1], batch[col2], truncation=True, max_length=max_length)

    tokenized = raw.map(tokenize, batched=True)
    keep_cols = {"input_ids", "attention_mask", "label"}
    tokenized = tokenized.remove_columns(
        [c for c in tokenized["train"].column_names if c not in keep_cols]
    )
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch")

    train_ds = tokenized["train"]
    dev_ds = tokenized[dev_split]

    if subset_train is not None:
        train_ds = train_ds.shuffle(seed=seed).select(range(min(subset_train, len(train_ds))))
    if subset_dev is not None:
        dev_ds = dev_ds.shuffle(seed=seed).select(range(min(subset_dev, len(dev_ds))))

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return GlueLoaders(train=train_loader, dev=dev_loader, tokenizer=tokenizer, num_classes=num_classes)
