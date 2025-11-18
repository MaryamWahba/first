## Kaggle Medical LLM Fine-Tuning Setup

### 1. Notebook Bootstrap
- Switch Kaggle notebook to GPU (`P100` minimum, preference `A100`).
- Set internet on if account permits; otherwise upload required wheels ahead of time.
- Mount datasets already present at:
  - `/kaggle/input/mimic-iii-demo`
  - `/kaggle/input/pmc-patients`
  - `/kaggle/input/i2b2dataset`

```python
!python -m pip install --upgrade pip
!pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
!pip install transformers datasets accelerate peft bitsandbytes trl
!pip install spacy scikit-learn nltk rouge-score bert-score wandb evaluate
```

### 2. Data Ingestion Checks
- Verify directory structure and sample counts per dataset.
- Log schema overview for reproducibility.

```python
from pathlib import Path

roots = {
    "mimic_demo": Path("/kaggle/input/mimic-iii-demo"),
    "pmc_patients": Path("/kaggle/input/pmc-patients"),
    "i2b2": Path("/kaggle/input/i2b2dataset"),
}

for name, root in roots.items():
    print(name, sum(1 for _ in root.rglob("*.csv")))
```

### 3. Unified Preprocessing
- Build loaders that output JSONL records with `input_text`, `target`, `task_tag`.
- Enforce PHI scrubbing with spaCy/regex de-identification.
- Normalize field names, convert ICD codes to text when available.
- Partition splits using weighted ratios (e.g., 0.5 MIMIC, 0.3 PMC, 0.2 i2b2).

```python
import json
from datasets import Dataset, concatenate_datasets

def load_mimic():
    # implement extraction of discharge summaries + diagnoses
    ...

def load_pmc():
    # parse XML/JSON summaries
    ...

def load_i2b2():
    # extract annotated medication/diagnosis spans
    ...

train_splits = [load_mimic()["train"], load_pmc()["train"], load_i2b2()["train"]]
train = concatenate_datasets(train_splits)
train = train.shuffle(seed=42)
```

### 4. Quality Audits
- Compute token length stats to set truncation limits.
- Run PHI spot checks on random samples; maintain audit log.
- Deduplicate via hashing `(input_text, target)` pairs.

```python
def basic_stats(ds):
    lengths = ds.map(lambda x: {"input_len": len(x["input_text"].split())})
    print(lengths["input_len"].mean(), lengths["input_len"].max())
```

### 5. Cross-Validation & Splits
- Create 5-fold splits using `StratifiedKFold` on `task_tag` to preserve proportions.
- Export folds to `/kaggle/working/data/fold_{k}.jsonl` for reuse.

```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(train, train["task_tag"])):
    train.select(train_idx).to_json(f"/kaggle/working/data/train_fold{fold_idx}.jsonl")
    train.select(val_idx).to_json(f"/kaggle/working/data/val_fold{fold_idx}.jsonl")
```

### 6. Notebook Environment Hardening
- Enable `wandb` logging (optional): `!wandb login $WANDB_API_KEY`.
- Configure `accelerate config` for single-GPU with mixed precision.
- Save processed datasets to `/kaggle/working` to persist in output.

### 7. Smoke Test the Pipeline
- Run preprocessing on 1k samples to validate end-to-end flow.
- Calculate ROUGE and F1 on dummy predictions to confirm metric hooks.

```python
from evaluate import load as load_metric

rouge = load_metric("rouge")
bert = load_metric("bertscore")
f1 = load_metric("f1")
```

### 8. Next Steps (Post Month 3)
- Transition to fine-tuning with LoRA/QLoRA on chosen base models.
- Use processed folds to train summarization and diagnosis heads.
- Track performance per dataset to monitor generalizability.

