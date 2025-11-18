"""
Medical LLM Fine-tuning - Master Notebook
Run this complete pipeline in a single Kaggle notebook

This script combines all steps:
1. Environment Setup
2. Data Exploration
3. Data Preprocessing
4. Model Training
5. Model Evaluation

Usage:
    Run each section sequentially in your Kaggle notebook
"""

# ============================================================================
# SECTION 1: ENVIRONMENT SETUP
# ============================================================================

print("=" * 80)
print("SECTION 1: ENVIRONMENT SETUP")
print("=" * 80)

import subprocess
import sys

def install_dependencies():
    """Install all required packages"""
    packages = [
        "transformers==4.36.0",
        "datasets==2.16.0",
        "peft==0.7.1",
        "bitsandbytes==0.41.3",
        "accelerate==0.25.0",
        "trl==0.7.4",
        "evaluate==0.4.1",
        "rouge-score==0.1.2",
        "bert-score==0.3.13",
        "scikit-learn",
        "spacy",
        "nltk",
    ]
    
    for package in packages:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])
    
    # Download spaCy model
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm", "-q"])
    
    # Download NLTK data
    import nltk
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    
    print("✓ All dependencies installed!")

# Uncomment to install (run once)
# install_dependencies()

# Verify environment
import torch
print(f"\n✓ PyTorch version: {torch.__version__}")
print(f"✓ CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")

# ============================================================================
# SECTION 2: DATA EXPLORATION
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 2: DATA EXPLORATION")
print("=" * 80)

import os
import pandas as pd
import numpy as np
from pathlib import Path

# Dataset paths
MIMIC_PATH = "/kaggle/input/mimic-iii-demo"
PMC_PATH = "/kaggle/input/pmc-patients"
I2B2_PATH = "/kaggle/input/i2b2dataset"

# Check if paths exist
print("\nChecking dataset paths...")
for name, path in [("MIMIC-III", MIMIC_PATH), ("PMC-Patients", PMC_PATH), ("i2b2", I2B2_PATH)]:
    exists = os.path.exists(path)
    print(f"{'✓' if exists else '✗'} {name}: {path}")

# Load MIMIC-III tables
print("\nLoading MIMIC-III data...")
try:
    noteevents_path = next(Path(MIMIC_PATH).rglob("NOTEEVENTS.csv"), None)
    if noteevents_path:
        noteevents = pd.read_csv(noteevents_path)
        print(f"✓ NOTEEVENTS: {len(noteevents)} records")
        print(f"  Categories: {noteevents['CATEGORY'].value_counts().to_dict()}")
    
    admissions_path = next(Path(MIMIC_PATH).rglob("ADMISSIONS.csv"), None)
    if admissions_path:
        admissions = pd.read_csv(admissions_path)
        print(f"✓ ADMISSIONS: {len(admissions)} records")
    
    diagnoses_path = next(Path(MIMIC_PATH).rglob("DIAGNOSES_ICD.csv"), None)
    if diagnoses_path:
        diagnoses = pd.read_csv(diagnoses_path)
        print(f"✓ DIAGNOSES: {len(diagnoses)} records")
    
    d_icd_path = next(Path(MIMIC_PATH).rglob("D_ICD_DIAGNOSES.csv"), None)
    if d_icd_path:
        d_icd_diagnoses = pd.read_csv(d_icd_path)
        print(f"✓ D_ICD_DIAGNOSES: {len(d_icd_diagnoses)} records")

except Exception as e:
    print(f"⚠ Error loading MIMIC-III: {e}")

# ============================================================================
# SECTION 3: DATA PREPROCESSING
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 3: DATA PREPROCESSING")
print("=" * 80)

import re
import spacy
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Load spaCy
try:
    nlp = spacy.load("en_core_web_sm")
except:
    print("⚠ spaCy model not loaded")
    nlp = None

def deidentify_text(text):
    """Remove PHI from text"""
    if pd.isna(text):
        return ""
    text = str(text)
    
    # Remove dates, times, phone numbers, etc.
    text = re.sub(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b', '[DATE]', text)
    text = re.sub(r'\b\d{1,2}:\d{2}(:\d{2})?\s*(AM|PM|am|pm)?\b', '[TIME]', text)
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', text)
    text = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[SSN]', text)
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
    text = re.sub(r'\b(9[0-9]|[1-9]\d{2,})\s*year', '[AGE] year', text, flags=re.IGNORECASE)
    
    return text

def clean_text(text):
    """Clean and normalize text"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\-\./\(\)]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def process_text(text):
    """Full preprocessing pipeline"""
    text = deidentify_text(text)
    text = clean_text(text)
    return text

# Create dataset
print("\nCreating dataset from MIMIC-III...")

# Merge tables
merged = noteevents.merge(admissions[['HADM_ID', 'DIAGNOSIS']], on='HADM_ID', how='left')

# Add ICD descriptions if available
if 'diagnoses' in locals() and 'd_icd_diagnoses' in locals():
    primary_diag = diagnoses.groupby('HADM_ID').first().reset_index()
    primary_diag = primary_diag.merge(
        d_icd_diagnoses[['ICD9_CODE', 'SHORT_TITLE', 'LONG_TITLE']],
        on='ICD9_CODE',
        how='left'
    )
    merged = merged.merge(
        primary_diag[['HADM_ID', 'SHORT_TITLE', 'LONG_TITLE']],
        on='HADM_ID',
        how='left'
    )

# Filter relevant categories
relevant_categories = ['Discharge summary', 'Radiology', 'Physician ', 'Nursing/other']
merged = merged[merged['CATEGORY'].isin(relevant_categories)]

print(f"Processing {len(merged)} notes...")

# Create dataset
dataset = []
for idx, row in tqdm(merged.iterrows(), total=len(merged), desc="Processing"):
    input_text = process_text(row['TEXT'])
    
    target_parts = []
    if pd.notna(row.get('DIAGNOSIS')):
        target_parts.append(str(row['DIAGNOSIS']))
    if pd.notna(row.get('SHORT_TITLE')):
        target_parts.append(str(row['SHORT_TITLE']))
    
    target = ' | '.join(target_parts)
    target = clean_text(target)
    
    if len(input_text) > 100 and len(target) > 10:
        dataset.append({
            'input_text': input_text,
            'target_summary': target,
            'category': row['CATEGORY'],
            'source': 'mimic'
        })

df = pd.DataFrame(dataset)
print(f"✓ Created {len(df)} examples")

# Split dataset
print("\nSplitting dataset...")
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

print(f"✓ Train: {len(train_df)}")
print(f"✓ Val: {len(val_df)}")
print(f"✓ Test: {len(test_df)}")

# Save datasets
train_df.to_csv('/kaggle/working/train_data.csv', index=False)
val_df.to_csv('/kaggle/working/val_data.csv', index=False)
test_df.to_csv('/kaggle/working/test_data.csv', index=False)

print("✓ Datasets saved!")

# ============================================================================
# SECTION 4: MODEL TRAINING
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 4: MODEL TRAINING")
print("=" * 80)

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset

# Configuration
MODEL_NAME = "meta-llama/Llama-2-7b-hf"  # Change as needed
MAX_LENGTH = 512
OUTPUT_DIR = "/kaggle/working/results"

print(f"\nModel: {MODEL_NAME}")
print(f"Max length: {MAX_LENGTH}")

# Load model and tokenizer
print("\nLoading model and tokenizer...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

print("✓ Model and tokenizer loaded")

# Setup LoRA
print("\nSetting up LoRA...")
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Prepare datasets
print("\nPreparing datasets...")

def create_prompt(input_text, target_summary):
    return f"""### Instruction:
You are a medical AI assistant. Summarize the following clinical note and extract the primary diagnosis.

### Clinical Note:
{input_text[:2000]}

### Response:
{target_summary}"""

def tokenize_function(examples):
    prompts = [create_prompt(examples['input_text'][i], examples['target_summary'][i]) 
               for i in range(len(examples['input_text']))]
    
    tokenized = tokenizer(
        prompts,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors="pt"
    )
    
    tokenized["labels"] = tokenized["input_ids"].clone()
    return tokenized

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

train_tokenized = train_dataset.map(
    tokenize_function,
    batched=True,
    batch_size=100,
    remove_columns=train_dataset.column_names,
    desc="Tokenizing train"
)

val_tokenized = val_dataset.map(
    tokenize_function,
    batched=True,
    batch_size=100,
    remove_columns=val_dataset.column_names,
    desc="Tokenizing val"
)

print(f"✓ Train tokenized: {len(train_tokenized)}")
print(f"✓ Val tokenized: {len(val_tokenized)}")

# Training arguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    weight_decay=0.01,
    warmup_steps=100,
    logging_steps=10,
    evaluation_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=3,
    load_best_model_at_end=True,
    fp16=True,
    report_to="none",
    remove_unused_columns=False,
)

# Initialize trainer
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# Train
print("\n🚀 Starting training...")
trainer.train()

# Save model
final_model_path = f"{OUTPUT_DIR}/final_model"
trainer.save_model(final_model_path)
tokenizer.save_pretrained(final_model_path)

print(f"\n✓ Training complete! Model saved to: {final_model_path}")

# ============================================================================
# SECTION 5: MODEL EVALUATION
# ============================================================================

print("\n" + "=" * 80)
print("SECTION 5: MODEL EVALUATION")
print("=" * 80)

from evaluate import load
from peft import PeftModel
import json

# Load metrics
rouge = load("rouge")
bertscore = load("bertscore")

# Load trained model
print("\nLoading trained model...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.float16,
)

model = PeftModel.from_pretrained(base_model, final_model_path)
model.eval()

print("✓ Model loaded")

# Generate predictions
print("\nGenerating predictions...")

def generate_summary(input_text):
    prompt = f"""### Instruction:
You are a medical AI assistant. Summarize the following clinical note and extract the primary diagnosis.

### Clinical Note:
{input_text[:2000]}

### Response:
"""
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "### Response:" in generated:
        response = generated.split("### Response:")[-1].strip()
    else:
        response = generated
    
    return response

# Evaluate on test set (limit for speed)
predictions = []
references = []

print(f"Evaluating on {min(100, len(test_df))} samples...")

for idx, row in tqdm(test_df.head(100).iterrows(), total=min(100, len(test_df))):
    try:
        pred = generate_summary(row['input_text'])
        predictions.append(pred)
        references.append(row['target_summary'])
    except Exception as e:
        print(f"⚠ Error: {e}")
        predictions.append("")
        references.append(row['target_summary'])

# Compute metrics
print("\nComputing metrics...")

rouge_results = rouge.compute(predictions=predictions, references=references, use_stemmer=True)

bert_results = bertscore.compute(
    predictions=predictions[:50],
    references=references[:50],
    lang="en",
    model_type="microsoft/deberta-base-mnli"
)

metrics = {
    'rouge1': rouge_results['rouge1'],
    'rouge2': rouge_results['rouge2'],
    'rougeL': rouge_results['rougeL'],
    'bertscore_f1': np.mean(bert_results['f1']),
}

# Print results
print("\n" + "=" * 80)
print("EVALUATION RESULTS")
print("=" * 80)
print(f"\nROUGE-1: {metrics['rouge1']:.4f}")
print(f"ROUGE-2: {metrics['rouge2']:.4f}")
print(f"ROUGE-L: {metrics['rougeL']:.4f}")
print(f"BERTScore F1: {metrics['bertscore_f1']:.4f}")

# Save results
with open('/kaggle/working/evaluation_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

results_df = test_df.head(100).copy()
results_df['prediction'] = predictions
results_df.to_csv('/kaggle/working/predictions.csv', index=False)

print("\n✓ Results saved!")

# Show sample predictions
print("\n" + "=" * 80)
print("SAMPLE PREDICTIONS")
print("=" * 80)

for i in range(min(3, len(predictions))):
    print(f"\n{'=' * 80}")
    print(f"Sample {i+1}")
    print(f"{'=' * 80}")
    print(f"\nInput (first 300 chars):")
    print(test_df.iloc[i]['input_text'][:300] + "...")
    print(f"\nGround Truth:")
    print(references[i])
    print(f"\nPrediction:")
    print(predictions[i])

print("\n" + "=" * 80)
print("PIPELINE COMPLETE!")
print("=" * 80)
