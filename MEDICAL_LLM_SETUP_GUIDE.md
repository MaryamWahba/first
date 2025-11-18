# Medical LLM Fine-tuning: Step-by-Step Implementation Guide

## Project Overview
Comparative study on fine-tuning LLMs for medical record summarization and diagnosis support using MIMIC-III Demo, PMC-Patients, and i2b2 datasets on Kaggle.

---

## Phase 1: Environment Setup (Week 1)

### Step 1.1: Initial Kaggle Notebook Setup
```python
# Create a new Kaggle notebook with GPU enabled (P100 or T4)
# Enable internet access for package downloads
# Add the three datasets to your notebook:
# - /kaggle/input/i2b2dataset
# - /kaggle/input/mimic-iii-demo
# - /kaggle/input/pmc-patients
```

### Step 1.2: Install Required Dependencies
```bash
# Install core libraries
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.36.0
pip install datasets==2.16.0
pip install peft==0.7.1
pip install bitsandbytes==0.41.3
pip install accelerate==0.25.0
pip install trl==0.7.4
pip install evaluate==0.4.1
pip install rouge-score==0.1.2
pip install bert-score==0.3.13
pip install scikit-learn==1.3.2
pip install pandas==2.1.4
pip install numpy==1.24.3
pip install spacy==3.7.2
pip install nltk==3.8.1
pip install wandb==0.16.1
pip install matplotlib seaborn

# Download spaCy model
python -m spacy download en_core_web_sm

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### Step 1.3: Verify GPU and Environment
```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

---

## Phase 2: Dataset Exploration and Analysis (Week 1-2)

### Step 2.1: Explore MIMIC-III Demo Dataset
```python
import os
import pandas as pd

# List all files in MIMIC-III Demo
mimic_path = "/kaggle/input/mimic-iii-demo"
for root, dirs, files in os.walk(mimic_path):
    print(f"Directory: {root}")
    for file in files[:10]:  # Show first 10 files
        print(f"  - {file}")

# Load key tables
noteevents = pd.read_csv(f"{mimic_path}/NOTEEVENTS.csv")
diagnoses = pd.read_csv(f"{mimic_path}/DIAGNOSES_ICD.csv")
admissions = pd.read_csv(f"{mimic_path}/ADMISSIONS.csv")

print(f"NOTEEVENTS shape: {noteevents.shape}")
print(f"DIAGNOSES_ICD shape: {diagnoses.shape}")
print(f"Sample note categories: {noteevents['CATEGORY'].value_counts()}")
```

### Step 2.2: Explore PMC-Patients Dataset
```python
# Explore PMC-Patients structure
pmc_path = "/kaggle/input/pmc-patients"
for root, dirs, files in os.walk(pmc_path):
    print(f"Directory: {root}")
    for file in files[:10]:
        print(f"  - {file}")

# Load and analyze
# Adjust based on actual file structure
```

### Step 2.3: Explore i2b2 Dataset
```python
# Explore i2b2 structure
i2b2_path = "/kaggle/input/i2b2dataset"
for root, dirs, files in os.walk(i2b2_path):
    print(f"Directory: {root}")
    for file in files[:10]:
        print(f"  - {file}")
```

### Step 2.4: Dataset Statistics and Quality Assessment
```python
# Create comprehensive dataset statistics
def analyze_dataset_quality(df, dataset_name):
    print(f"\n=== {dataset_name} Quality Analysis ===")
    print(f"Total records: {len(df)}")
    print(f"Missing values:\n{df.isnull().sum()}")
    print(f"Duplicate records: {df.duplicated().sum()}")
    
    # Text length analysis (if text column exists)
    if 'TEXT' in df.columns:
        df['text_length'] = df['TEXT'].str.len()
        print(f"Text length stats:\n{df['text_length'].describe()}")
    
    return df

# Apply to each dataset
noteevents_analyzed = analyze_dataset_quality(noteevents, "MIMIC-III NOTEEVENTS")
```

---

## Phase 3: Data Preprocessing Pipeline (Week 2-3)

### Step 3.1: De-identification and Privacy Protection
```python
import re
import spacy

nlp = spacy.load("en_core_web_sm")

def deidentify_text(text):
    """Remove PHI (Protected Health Information) from clinical text"""
    if pd.isna(text):
        return ""
    
    # Remove dates (various formats)
    text = re.sub(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b', '[DATE]', text)
    text = re.sub(r'\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b', '[DATE]', text)
    
    # Remove times
    text = re.sub(r'\b\d{1,2}:\d{2}(:\d{2})?\s*(AM|PM|am|pm)?\b', '[TIME]', text)
    
    # Remove phone numbers
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', text)
    
    # Remove SSN
    text = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[SSN]', text)
    
    # Remove email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
    
    # Remove ages > 89 (HIPAA requirement)
    text = re.sub(r'\b(9[0-9]|[1-9]\d{2,})\s*year', '[AGE]', text)
    
    # Use spaCy to detect and remove person names
    doc = nlp(text[:100000])  # Limit for performance
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            text = text.replace(ent.text, '[NAME]')
    
    return text

# Test de-identification
sample_text = "Patient John Doe, age 45, visited on 01/15/2023 at 2:30 PM. Phone: 555-123-4567"
print(deidentify_text(sample_text))
```

### Step 3.2: Text Cleaning and Normalization
```python
import nltk
from nltk.corpus import stopwords

def clean_clinical_text(text):
    """Clean and normalize clinical text"""
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters but keep medical abbreviations
    text = re.sub(r'[^\w\s\-\.]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove very short tokens (< 2 chars) except common medical abbreviations
    medical_abbrev = {'bp', 'hr', 'rr', 'o2', 'iv', 'po', 'im', 'sc'}
    tokens = text.split()
    tokens = [t for t in tokens if len(t) >= 2 or t in medical_abbrev]
    text = ' '.join(tokens)
    
    return text

# Test cleaning
sample = "Patient's BP was 120/80, HR: 72 bpm. Administered IV fluids!!!"
print(clean_clinical_text(sample))
```

### Step 3.3: Create Unified Dataset Format
```python
def create_summarization_dataset(noteevents_df, diagnoses_df, admissions_df):
    """
    Create dataset for summarization task
    Format: {
        'input_text': clinical note,
        'target_summary': diagnosis/summary,
        'metadata': additional info
    }
    """
    # Merge notes with diagnoses
    merged = noteevents_df.merge(
        admissions_df[['HADM_ID', 'DIAGNOSIS']], 
        on='HADM_ID', 
        how='left'
    )
    
    # Filter for relevant note categories
    relevant_categories = ['Discharge summary', 'Radiology', 'Physician ', 'Nursing/other']
    merged = merged[merged['CATEGORY'].isin(relevant_categories)]
    
    # Create dataset
    dataset = []
    for idx, row in merged.iterrows():
        # De-identify and clean
        input_text = deidentify_text(row['TEXT'])
        input_text = clean_clinical_text(input_text)
        
        target = clean_clinical_text(str(row['DIAGNOSIS']))
        
        if len(input_text) > 100 and len(target) > 10:  # Quality filter
            dataset.append({
                'input_text': input_text,
                'target_summary': target,
                'category': row['CATEGORY'],
                'hadm_id': row['HADM_ID']
            })
    
    return pd.DataFrame(dataset)

# Create dataset
summarization_data = create_summarization_dataset(noteevents, diagnoses, admissions)
print(f"Created {len(summarization_data)} summarization examples")
print(summarization_data.head())
```

### Step 3.4: Process PMC-Patients Dataset
```python
def process_pmc_patients(pmc_path):
    """Process PMC-Patients dataset for summarization"""
    # This will depend on the actual structure of your PMC-Patients dataset
    # Typically it contains patient case reports with summaries
    
    # Example structure (adjust based on actual format):
    # - patient_uid
    # - patient_text (full case report)
    # - patient_summary
    
    dataset = []
    # Add your processing logic here based on file structure
    
    return pd.DataFrame(dataset)

# pmc_data = process_pmc_patients("/kaggle/input/pmc-patients")
```

### Step 3.5: Process i2b2 Dataset
```python
def process_i2b2_dataset(i2b2_path):
    """Process i2b2 annotated clinical text"""
    # i2b2 typically has XML or text files with annotations
    # Extract text and annotations for diagnosis extraction
    
    dataset = []
    # Add your processing logic here based on file structure
    
    return pd.DataFrame(dataset)

# i2b2_data = process_i2b2_dataset("/kaggle/input/i2b2dataset")
```

### Step 3.6: Combine and Split Datasets
```python
from sklearn.model_selection import train_test_split

def create_train_val_test_split(datasets_dict, weights=None):
    """
    Combine multiple datasets with optional weighting
    
    Args:
        datasets_dict: {'mimic': df1, 'pmc': df2, 'i2b2': df3}
        weights: {'mimic': 0.5, 'pmc': 0.3, 'i2b2': 0.2}
    """
    if weights is None:
        weights = {k: 1.0/len(datasets_dict) for k in datasets_dict.keys()}
    
    # Sample from each dataset according to weights
    combined_data = []
    total_samples = sum(len(df) for df in datasets_dict.values())
    
    for name, df in datasets_dict.items():
        n_samples = int(total_samples * weights[name])
        if len(df) > n_samples:
            sampled = df.sample(n=n_samples, random_state=42)
        else:
            sampled = df
        sampled['source'] = name
        combined_data.append(sampled)
    
    combined_df = pd.concat(combined_data, ignore_index=True)
    
    # Shuffle
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Split: 80% train, 10% val, 10% test
    train_df, temp_df = train_test_split(combined_df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Source distribution in train:\n{train_df['source'].value_counts()}")
    
    return train_df, val_df, test_df

# Example usage
datasets = {
    'mimic': summarization_data,
    # 'pmc': pmc_data,
    # 'i2b2': i2b2_data
}

weights = {'mimic': 0.5, 'pmc': 0.3, 'i2b2': 0.2}
train_df, val_df, test_df = create_train_val_test_split(datasets, weights)
```

### Step 3.7: Save Preprocessed Data
```python
# Save to CSV for easy loading
train_df.to_csv('/kaggle/working/train_data.csv', index=False)
val_df.to_csv('/kaggle/working/val_data.csv', index=False)
test_df.to_csv('/kaggle/working/test_data.csv', index=False)

# Also save as JSON for Hugging Face datasets
train_df.to_json('/kaggle/working/train_data.json', orient='records', lines=True)
val_df.to_json('/kaggle/working/val_data.json', orient='records', lines=True)
test_df.to_json('/kaggle/working/test_data.json', orient='records', lines=True)

print("Preprocessed data saved successfully!")
```

---

## Phase 4: Model Setup and Tokenization (Week 3-4)

### Step 4.1: Load Base Model
```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch

# Configure 4-bit quantization for memory efficiency
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# Load model (start with smaller model for testing)
model_name = "meta-llama/Llama-2-7b-hf"  # or "mistralai/Mistral-7B-v0.1"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

print(f"Model loaded: {model_name}")
print(f"Model parameters: {model.num_parameters() / 1e9:.2f}B")
```

### Step 4.2: Prepare Dataset for Training
```python
from datasets import Dataset, DatasetDict

def create_prompt(example):
    """Create instruction-following prompt for medical summarization"""
    prompt = f"""### Instruction:
You are a medical AI assistant. Summarize the following clinical note and extract the primary diagnosis.

### Clinical Note:
{example['input_text'][:2000]}  # Limit length

### Response:
{example['target_summary']}"""
    return prompt

def tokenize_function(examples):
    """Tokenize examples for training"""
    prompts = [create_prompt(ex) for ex in examples]
    
    tokenized = tokenizer(
        prompts,
        truncation=True,
        max_length=512,  # Adjust based on GPU memory
        padding="max_length",
        return_tensors="pt"
    )
    
    tokenized["labels"] = tokenized["input_ids"].clone()
    
    return tokenized

# Load preprocessed data
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)
test_dataset = Dataset.from_pandas(test_df)

# Tokenize
train_tokenized = train_dataset.map(
    lambda x: tokenize_function([x]),
    batched=False,
    remove_columns=train_dataset.column_names
)

val_tokenized = val_dataset.map(
    lambda x: tokenize_function([x]),
    batched=False,
    remove_columns=val_dataset.column_names
)

print(f"Tokenized train size: {len(train_tokenized)}")
print(f"Tokenized val size: {len(val_tokenized)}")
```

### Step 4.3: Configure LoRA/QLoRA
```python
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Prepare model for k-bit training
model = prepare_model_for_kbit_training(model)

# Configure LoRA
lora_config = LoraConfig(
    r=16,  # Rank
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Adjust for model
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Apply LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

---

## Phase 5: Training Configuration (Week 4-5)

### Step 5.1: Setup Training Arguments
```python
from transformers import TrainingArguments, Trainer
import wandb

# Initialize Weights & Biases (optional but recommended)
# wandb.login()  # Use your API key
# wandb.init(project="medical-llm-finetuning", name="llama2-7b-lora")

training_args = TrainingArguments(
    output_dir="/kaggle/working/results",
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
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=True,
    report_to="wandb",  # or "none" if not using wandb
    run_name="medical-llm-run-1",
)
```

### Step 5.2: Define Evaluation Metrics
```python
from evaluate import load
import numpy as np

rouge = load("rouge")
bertscore = load("bertscore")

def compute_metrics(eval_pred):
    """Compute ROUGE and BERTScore metrics"""
    predictions, labels = eval_pred
    
    # Decode predictions and labels
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Compute ROUGE
    rouge_results = rouge.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=True
    )
    
    # Compute BERTScore (sample for speed)
    sample_size = min(50, len(decoded_preds))
    bert_results = bertscore.compute(
        predictions=decoded_preds[:sample_size],
        references=decoded_labels[:sample_size],
        lang="en"
    )
    
    return {
        "rouge1": rouge_results["rouge1"],
        "rouge2": rouge_results["rouge2"],
        "rougeL": rouge_results["rougeL"],
        "bertscore_f1": np.mean(bert_results["f1"]),
    }
```

### Step 5.3: Initialize Trainer
```python
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

print("Trainer initialized successfully!")
```

---

## Phase 6: Training Execution (Week 5-7)

### Step 6.1: Start Training
```python
# Train the model
print("Starting training...")
trainer.train()

# Save the final model
trainer.save_model("/kaggle/working/final_model")
tokenizer.save_pretrained("/kaggle/working/final_model")

print("Training completed and model saved!")
```

### Step 6.2: Monitor Training Progress
```python
# View training logs
import matplotlib.pyplot as plt

# Plot training loss
log_history = trainer.state.log_history
train_loss = [log['loss'] for log in log_history if 'loss' in log]
eval_loss = [log['eval_loss'] for log in log_history if 'eval_loss' in log]

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_loss)
plt.title('Training Loss')
plt.xlabel('Steps')
plt.ylabel('Loss')

plt.subplot(1, 2, 2)
plt.plot(eval_loss)
plt.title('Validation Loss')
plt.xlabel('Eval Steps')
plt.ylabel('Loss')

plt.tight_layout()
plt.savefig('/kaggle/working/training_curves.png')
plt.show()
```

---

## Phase 7: Evaluation and Testing (Week 7-8)

### Step 7.1: Evaluate on Test Set
```python
# Evaluate on test set
test_tokenized = test_dataset.map(
    lambda x: tokenize_function([x]),
    batched=False,
    remove_columns=test_dataset.column_names
)

test_results = trainer.evaluate(test_tokenized)
print("Test Results:")
for key, value in test_results.items():
    print(f"  {key}: {value:.4f}")
```

### Step 7.2: Generate Sample Predictions
```python
def generate_summary(clinical_note, max_length=256):
    """Generate summary for a clinical note"""
    prompt = f"""### Instruction:
You are a medical AI assistant. Summarize the following clinical note and extract the primary diagnosis.

### Clinical Note:
{clinical_note}

### Response:
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        num_return_sequences=1,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
    )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the response part
    response = generated_text.split("### Response:")[-1].strip()
    
    return response

# Test on sample cases
for i in range(3):
    sample = test_df.iloc[i]
    print(f"\n{'='*80}")
    print(f"Sample {i+1}")
    print(f"{'='*80}")
    print(f"Input (first 500 chars):\n{sample['input_text'][:500]}...")
    print(f"\nGround Truth:\n{sample['target_summary']}")
    print(f"\nGenerated Summary:\n{generate_summary(sample['input_text'])}")
```

### Step 7.3: Comprehensive Evaluation Metrics
```python
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def comprehensive_evaluation(test_df, model, tokenizer):
    """Perform comprehensive evaluation"""
    predictions = []
    references = []
    
    for idx, row in test_df.iterrows():
        pred = generate_summary(row['input_text'])
        predictions.append(pred)
        references.append(row['target_summary'])
        
        if idx >= 100:  # Limit for speed
            break
    
    # ROUGE scores
    rouge_results = rouge.compute(
        predictions=predictions,
        references=references,
        use_stemmer=True
    )
    
    # BERTScore
    bert_results = bertscore.compute(
        predictions=predictions,
        references=references,
        lang="en"
    )
    
    results = {
        'rouge1': rouge_results['rouge1'],
        'rouge2': rouge_results['rouge2'],
        'rougeL': rouge_results['rougeL'],
        'bertscore_precision': np.mean(bert_results['precision']),
        'bertscore_recall': np.mean(bert_results['recall']),
        'bertscore_f1': np.mean(bert_results['f1']),
    }
    
    return results, predictions, references

# Run comprehensive evaluation
eval_results, preds, refs = comprehensive_evaluation(test_df, model, tokenizer)

print("\n=== Comprehensive Evaluation Results ===")
for metric, score in eval_results.items():
    print(f"{metric}: {score:.4f}")
```

---

## Phase 8: Cross-Validation and Generalization (Week 8-9)

### Step 8.1: K-Fold Cross-Validation
```python
from sklearn.model_selection import KFold

def k_fold_cross_validation(combined_df, k=5):
    """Perform k-fold cross-validation"""
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(combined_df)):
        print(f"\n{'='*80}")
        print(f"Training Fold {fold + 1}/{k}")
        print(f"{'='*80}")
        
        train_fold = combined_df.iloc[train_idx]
        val_fold = combined_df.iloc[val_idx]
        
        # Train model on this fold
        # (Use the same training pipeline as above)
        
        # Evaluate
        # fold_metrics = evaluate_fold(model, val_fold)
        # fold_results.append(fold_metrics)
    
    # Aggregate results
    # avg_results = aggregate_fold_results(fold_results)
    
    return fold_results

# Run cross-validation (optional, time-consuming)
# cv_results = k_fold_cross_validation(combined_df, k=5)
```

### Step 8.2: Cross-Dataset Evaluation
```python
def cross_dataset_evaluation(model, tokenizer):
    """Evaluate model on each dataset separately"""
    results = {}
    
    for dataset_name in ['mimic', 'pmc', 'i2b2']:
        dataset_subset = test_df[test_df['source'] == dataset_name]
        
        if len(dataset_subset) > 0:
            metrics, _, _ = comprehensive_evaluation(
                dataset_subset, 
                model, 
                tokenizer
            )
            results[dataset_name] = metrics
            
            print(f"\n=== {dataset_name.upper()} Results ===")
            for metric, score in metrics.items():
                print(f"{metric}: {score:.4f}")
    
    return results

# Run cross-dataset evaluation
# cross_dataset_results = cross_dataset_evaluation(model, tokenizer)
```

---

## Phase 9: Model Comparison and Analysis (Week 9-10)

### Step 9.1: Compare Multiple Models
```python
# Train and evaluate multiple models
models_to_compare = [
    "meta-llama/Llama-2-7b-hf",
    "mistralai/Mistral-7B-v0.1",
    # "deepseek-ai/deepseek-llm-7b-base",  # If available
]

comparison_results = {}

for model_name in models_to_compare:
    print(f"\n{'='*80}")
    print(f"Training {model_name}")
    print(f"{'='*80}")
    
    # Load and train model
    # (Use the same pipeline as above)
    
    # Evaluate
    # results = comprehensive_evaluation(test_df, model, tokenizer)
    # comparison_results[model_name] = results
```

### Step 9.2: Visualization and Reporting
```python
import seaborn as sns

def create_comparison_plots(comparison_results):
    """Create visualization comparing different models"""
    
    # Prepare data for plotting
    models = list(comparison_results.keys())
    metrics = ['rouge1', 'rouge2', 'rougeL', 'bertscore_f1']
    
    data = []
    for model in models:
        for metric in metrics:
            data.append({
                'Model': model.split('/')[-1],
                'Metric': metric,
                'Score': comparison_results[model][metric]
            })
    
    df_plot = pd.DataFrame(data)
    
    # Create bar plot
    plt.figure(figsize=(14, 6))
    sns.barplot(data=df_plot, x='Metric', y='Score', hue='Model')
    plt.title('Model Comparison: Evaluation Metrics')
    plt.ylabel('Score')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('/kaggle/working/model_comparison.png', dpi=300)
    plt.show()

# create_comparison_plots(comparison_results)
```

---

## Phase 10: Documentation and Reporting (Week 10-12)

### Step 10.1: Generate Final Report
```python
def generate_final_report(results, save_path='/kaggle/working/final_report.md'):
    """Generate comprehensive final report"""
    
    report = f"""# Medical LLM Fine-tuning: Final Report

## Project Overview
- **Objective**: Fine-tune LLMs for medical record summarization and diagnosis support
- **Datasets**: MIMIC-III Demo, PMC-Patients, i2b2
- **Models Evaluated**: {', '.join(results.keys())}

## Dataset Statistics
- **Total Training Samples**: {len(train_df)}
- **Total Validation Samples**: {len(val_df)}
- **Total Test Samples**: {len(test_df)}

## Model Performance

### Overall Results
"""
    
    for model_name, metrics in results.items():
        report += f"\n#### {model_name}\n"
        for metric, score in metrics.items():
            report += f"- **{metric}**: {score:.4f}\n"
    
    report += """
## Key Findings
1. [Add your findings here]
2. [Add your findings here]
3. [Add your findings here]

## Limitations
1. [Add limitations here]
2. [Add limitations here]

## Future Work
1. [Add future work here]
2. [Add future work here]

## Conclusion
[Add your conclusion here]
"""
    
    with open(save_path, 'w') as f:
        f.write(report)
    
    print(f"Report saved to {save_path}")

# generate_final_report(comparison_results)
```

---

## Quick Start Checklist

### Week 1: Setup and Exploration
- [ ] Create Kaggle notebook with GPU
- [ ] Install all dependencies
- [ ] Explore all three datasets
- [ ] Document dataset structures
- [ ] Create initial statistics

### Week 2-3: Preprocessing
- [ ] Implement de-identification
- [ ] Create text cleaning pipeline
- [ ] Process MIMIC-III data
- [ ] Process PMC-Patients data
- [ ] Process i2b2 data
- [ ] Combine and split datasets
- [ ] Save preprocessed data

### Week 4-5: Model Setup and Training
- [ ] Load base model (LLaMA 2 7B)
- [ ] Configure LoRA/QLoRA
- [ ] Tokenize datasets
- [ ] Setup training arguments
- [ ] Initialize trainer
- [ ] Start training
- [ ] Monitor progress

### Week 6-7: Evaluation
- [ ] Evaluate on test set
- [ ] Generate sample predictions
- [ ] Compute comprehensive metrics
- [ ] Analyze results

### Week 8-9: Advanced Evaluation
- [ ] Perform cross-validation
- [ ] Cross-dataset evaluation
- [ ] Error analysis

### Week 10-12: Comparison and Reporting
- [ ] Train additional models
- [ ] Compare results
- [ ] Create visualizations
- [ ] Write final report
- [ ] Document findings

---

## Important Notes

1. **GPU Hours Management**: Kaggle provides limited GPU hours. Save checkpoints frequently and use efficient training strategies.

2. **Memory Management**: Use 4-bit quantization and gradient checkpointing to fit larger models in limited GPU memory.

3. **Data Privacy**: Always ensure de-identification is thorough before any analysis or model training.

4. **Reproducibility**: Set random seeds everywhere for reproducible results.

5. **Incremental Development**: Start with small subsets of data to test your pipeline before full-scale training.

6. **Version Control**: Save different versions of your notebook as you progress.

7. **Documentation**: Document all decisions, hyperparameters, and results as you go.

---

## Troubleshooting

### Out of Memory Errors
- Reduce batch size
- Increase gradient accumulation steps
- Use smaller max_length for tokenization
- Enable gradient checkpointing

### Slow Training
- Reduce dataset size for initial experiments
- Use mixed precision training (fp16)
- Optimize data loading with num_workers

### Poor Results
- Check data quality and preprocessing
- Adjust learning rate
- Increase training epochs
- Try different prompt formats
- Experiment with different LoRA configurations

---

## Resources

- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [MIMIC-III Documentation](https://mimic.mit.edu/)
- [i2b2 NLP Challenges](https://www.i2b2.org/NLP/)

---

**Good luck with your medical LLM fine-tuning project!**
