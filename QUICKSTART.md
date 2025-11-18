# 🚀 Quick Start Guide - Medical LLM Fine-tuning on Kaggle

## ⚡ 5-Minute Setup

### Step 1: Create Kaggle Notebook (1 min)
1. Go to [Kaggle.com](https://www.kaggle.com/)
2. Click "Code" → "New Notebook"
3. Settings → Accelerator → **GPU T4 x2**
4. Settings → Internet → **On**

### Step 2: Add Datasets (2 min)
Click "+ Add Data" and search for:
- `mimic-iii-demo`
- `pmc-patients`
- `i2b2dataset`

Verify paths exist:
- `/kaggle/input/mimic-iii-demo`
- `/kaggle/input/pmc-patients`
- `/kaggle/input/i2b2dataset`

### Step 3: Copy Master Notebook (2 min)
Copy the entire content of `master_notebook.py` into your Kaggle notebook and run!

---

## 📋 Complete Step-by-Step Instructions

### Option A: Use Master Notebook (Recommended)

**Single Cell Approach:**
```python
# Copy entire content of master_notebook.py into one cell
# Run the cell - it will execute all steps sequentially
```

### Option B: Use Individual Scripts

**Cell 1: Environment Setup**
```python
!pip install -q transformers datasets peft bitsandbytes accelerate evaluate rouge-score bert-score scikit-learn spacy nltk
!python -m spacy download en_core_web_sm

import torch
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

**Cell 2: Data Exploration**
```python
# Copy content from 02_data_exploration.py
# Or upload file and run:
!python 02_data_exploration.py
```

**Cell 3: Data Preprocessing**
```python
# Copy content from 03_data_preprocessing.py
# Or:
!python 03_data_preprocessing.py
```

**Cell 4: Model Training**
```python
# Copy content from 04_model_training.py
# Or:
!python 04_model_training.py
```

**Cell 5: Model Evaluation**
```python
# Copy content from 05_model_evaluation.py
# Or:
!python 05_model_evaluation.py
```

---

## 🎯 What Each Step Does

### 1️⃣ Environment Setup
- Installs all required packages
- Downloads spaCy and NLTK models
- Verifies GPU availability

**Time:** ~5 minutes

### 2️⃣ Data Exploration
- Loads MIMIC-III, PMC-Patients, i2b2 datasets
- Analyzes data structure and quality
- Creates visualization plots
- Generates summary statistics

**Time:** ~2 minutes

**Outputs:**
- `note_categories.png`
- `text_length_dist.png`
- `dataset_summary.txt`

### 3️⃣ Data Preprocessing
- De-identifies PHI (dates, names, phone numbers, etc.)
- Cleans and normalizes text
- Creates train/val/test splits (80/10/10)
- Saves preprocessed datasets

**Time:** ~5-10 minutes

**Outputs:**
- `train_data.csv` / `train_data.json`
- `val_data.csv` / `val_data.json`
- `test_data.csv` / `test_data.json`
- `dataset_stats.json`

### 4️⃣ Model Training
- Loads LLaMA 2 7B with 4-bit quantization
- Applies LoRA for efficient fine-tuning
- Trains for 3 epochs
- Saves checkpoints and final model

**Time:** ~2-4 hours (depends on dataset size)

**Outputs:**
- `results/checkpoint-*/`
- `results/final_model/`
- Training logs

### 5️⃣ Model Evaluation
- Loads trained model
- Generates predictions on test set
- Computes ROUGE and BERTScore metrics
- Shows sample predictions

**Time:** ~10-20 minutes

**Outputs:**
- `evaluation_metrics.json`
- `predictions.csv`
- `evaluation_metrics.png`

---

## 📊 Expected Results

### Dataset Statistics
- **MIMIC-III Demo**: ~2,000 clinical notes
- **Combined Dataset**: ~1,500-2,000 examples after filtering
- **Train/Val/Test**: 80%/10%/10% split

### Training Metrics
- **Training Loss**: Should decrease from ~2.5 to ~1.5
- **Validation Loss**: Should decrease from ~2.3 to ~1.7
- **Training Time**: 2-4 hours on Kaggle GPU

### Evaluation Metrics (Expected Ranges)
- **ROUGE-1**: 0.30 - 0.50
- **ROUGE-2**: 0.15 - 0.30
- **ROUGE-L**: 0.25 - 0.45
- **BERTScore F1**: 0.60 - 0.75

---

## 🔧 Common Issues & Solutions

### Issue 1: Out of Memory (OOM)
**Error:** `CUDA out of memory`

**Solutions:**
```python
# Reduce batch size
per_device_train_batch_size=2  # Instead of 4

# Reduce max length
max_length=256  # Instead of 512

# Increase gradient accumulation
gradient_accumulation_steps=8  # Instead of 4
```

### Issue 2: Model Download Fails
**Error:** `Connection timeout` or `403 Forbidden`

**Solutions:**
1. Ensure Internet is enabled in Kaggle settings
2. Try alternative model:
   ```python
   model_name = "mistralai/Mistral-7B-v0.1"  # Instead of LLaMA
   ```
3. For gated models (LLaMA), get Hugging Face token:
   ```python
   from huggingface_hub import login
   login(token="your_token_here")
   ```

### Issue 3: Slow Training
**Problem:** Training taking too long

**Solutions:**
```python
# Reduce dataset size for testing
train_df = train_df.head(500)  # Use only 500 samples

# Reduce epochs
num_train_epochs=1  # Instead of 3

# Increase batch size (if memory allows)
per_device_train_batch_size=8
```

### Issue 4: Poor Results
**Problem:** Low ROUGE/BERTScore

**Solutions:**
1. **Increase training data:**
   ```python
   # Use full dataset instead of subset
   ```

2. **Adjust learning rate:**
   ```python
   learning_rate=1e-4  # Try lower
   # or
   learning_rate=5e-4  # Try higher
   ```

3. **Increase LoRA rank:**
   ```python
   r=32  # Instead of 16
   lora_alpha=64  # Instead of 32
   ```

4. **Train longer:**
   ```python
   num_train_epochs=5  # Instead of 3
   ```

### Issue 5: Dataset Not Found
**Error:** `Path does not exist`

**Solution:**
1. Verify datasets are added to notebook
2. Check exact path names:
   ```python
   import os
   print(os.listdir('/kaggle/input/'))
   ```
3. Update paths in code if different

---

## 💡 Tips for Success

### 1. Start Small
```python
# Test with small subset first
train_df = train_df.head(100)
val_df = val_df.head(20)
test_df = test_df.head(20)
```

### 2. Save Frequently
```python
# Save checkpoints every 100 steps
save_steps=100
```

### 3. Monitor GPU Usage
```python
# Check GPU memory
!nvidia-smi
```

### 4. Use Weights & Biases (Optional)
```python
# Install wandb
!pip install wandb

# Login
import wandb
wandb.login()

# Enable in training
report_to="wandb"
```

### 5. Version Your Notebook
- Save versions after each major step
- Use descriptive version names
- Keep notes on what changed

---

## 📈 Optimization Guide

### For Faster Training
1. **Increase batch size** (if memory allows)
2. **Reduce max_length** to 256 or 384
3. **Use smaller model** (7B instead of 13B)
4. **Enable gradient checkpointing**

### For Better Results
1. **Increase training epochs** to 5-10
2. **Use larger LoRA rank** (32 or 64)
3. **Lower learning rate** (1e-4)
4. **Add more training data**
5. **Experiment with prompt format**

### For Lower Memory Usage
1. **Use 4-bit quantization** (already enabled)
2. **Reduce batch size** to 1-2
3. **Reduce max_length** to 256
4. **Use gradient accumulation**

---

## 🎓 Next Steps After Basic Training

### 1. Compare Multiple Models
```python
models_to_try = [
    "meta-llama/Llama-2-7b-hf",
    "mistralai/Mistral-7B-v0.1",
    "microsoft/BioGPT-Large",
]
```

### 2. Hyperparameter Tuning
- Try different learning rates: [1e-4, 2e-4, 5e-4]
- Try different LoRA ranks: [8, 16, 32, 64]
- Try different batch sizes: [2, 4, 8]

### 3. Advanced Evaluation
- Cross-dataset evaluation
- Error analysis
- Clinical expert review
- Domain-specific metrics

### 4. Deployment
- Create inference API
- Build Gradio demo
- Export to ONNX for faster inference

---

## 📚 Resources

### Documentation
- [Transformers Docs](https://huggingface.co/docs/transformers)
- [PEFT Docs](https://huggingface.co/docs/peft)
- [MIMIC-III Docs](https://mimic.mit.edu/)

### Papers
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [Medical LLM Survey](https://arxiv.org/pdf/2406.03712)

### Community
- [Hugging Face Forums](https://discuss.huggingface.co/)
- [Kaggle Discussions](https://www.kaggle.com/discussions)

---

## ✅ Checklist

Before starting:
- [ ] Kaggle account created
- [ ] GPU enabled in notebook
- [ ] Internet enabled
- [ ] All 3 datasets added
- [ ] Paths verified

During training:
- [ ] Environment setup complete
- [ ] Data exploration done
- [ ] Preprocessing successful
- [ ] Training started
- [ ] Checkpoints saving

After training:
- [ ] Training completed
- [ ] Model saved
- [ ] Evaluation done
- [ ] Metrics computed
- [ ] Results documented

---

## 🎉 You're Ready!

Copy `master_notebook.py` into your Kaggle notebook and run it!

**Estimated Total Time:** 3-5 hours

**Good luck with your medical LLM fine-tuning! 🚀**
