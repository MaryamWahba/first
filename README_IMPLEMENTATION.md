# Medical LLM Fine-tuning Implementation Guide

## 🎯 Project Overview

This project implements a comparative study on fine-tuning Large Language Models (LLMs) for medical record summarization and diagnosis support using three datasets:
- **MIMIC-III Demo**: Clinical notes from ICU patients
- **PMC-Patients**: Patient case reports from PubMed Central
- **i2b2 Dataset**: Annotated clinical text

## 📁 Project Structure

```
medical-llm-finetuning/
├── 01_environment_setup.py       # Install dependencies and verify environment
├── 02_data_exploration.py        # Explore and analyze datasets
├── 03_data_preprocessing.py      # Preprocess and prepare data
├── 04_model_training.py          # Train LLM with LoRA/QLoRA
├── 05_model_evaluation.py        # Evaluate trained model
├── MEDICAL_LLM_SETUP_GUIDE.md   # Comprehensive setup guide
└── README_IMPLEMENTATION.md      # This file
```

## 🚀 Quick Start on Kaggle

### Step 1: Create Kaggle Notebook

1. Go to [Kaggle](https://www.kaggle.com/)
2. Create a new notebook
3. **Enable GPU**: Settings → Accelerator → GPU T4 x2 (or P100)
4. **Enable Internet**: Settings → Internet → On

### Step 2: Add Datasets

Add these datasets to your notebook:
1. **MIMIC-III Demo**: Search for "mimic-iii-demo" and add
2. **PMC-Patients**: Search for "pmc-patients" and add
3. **i2b2 Dataset**: Search for "i2b2dataset" and add

Verify paths:
- `/kaggle/input/mimic-iii-demo`
- `/kaggle/input/pmc-patients`
- `/kaggle/input/i2b2dataset`

### Step 3: Run Scripts in Order

#### Cell 1: Environment Setup
```python
# Copy the content of 01_environment_setup.py
# Or upload the file and run:
!python /kaggle/working/01_environment_setup.py
```

#### Cell 2: Data Exploration
```python
# Copy the content of 02_data_exploration.py
# Or run:
!python /kaggle/working/02_data_exploration.py
```

#### Cell 3: Data Preprocessing
```python
# Copy the content of 03_data_preprocessing.py
# Or run:
!python /kaggle/working/03_data_preprocessing.py
```

#### Cell 4: Model Training
```python
# Copy the content of 04_model_training.py
# Or run:
!python /kaggle/working/04_model_training.py
```

#### Cell 5: Model Evaluation
```python
# Copy the content of 05_model_evaluation.py
# Or run:
!python /kaggle/working/05_model_evaluation.py
```

## 📊 Expected Outputs

### After Data Preprocessing
- `train_data.csv` / `train_data.json`
- `val_data.csv` / `val_data.json`
- `test_data.csv` / `test_data.json`
- `dataset_stats.json`
- Visualization plots

### After Training
- `results/` directory with checkpoints
- `results/final_model/` with trained model
- Training logs and curves

### After Evaluation
- `evaluation_metrics.json`
- `predictions.csv`
- `evaluation_metrics.png`
- Sample predictions

## 🔧 Configuration Options

### Model Selection

You can change the base model in `04_model_training.py`:

```python
# Options:
model_name = "meta-llama/Llama-2-7b-hf"           # LLaMA 2 7B
model_name = "meta-llama/Llama-2-13b-hf"          # LLaMA 2 13B
model_name = "mistralai/Mistral-7B-v0.1"          # Mistral 7B
model_name = "microsoft/BioGPT-Large"             # BioGPT (medical-specific)
```

### Training Hyperparameters

Adjust in `04_model_training.py`:

```python
trainer.train(
    num_epochs=3,                    # Number of training epochs
    batch_size=4,                    # Batch size per device
    gradient_accumulation_steps=4,   # Gradient accumulation
    learning_rate=2e-4,              # Learning rate
    warmup_steps=100,                # Warmup steps
)
```

### LoRA Configuration

Adjust in `04_model_training.py`:

```python
trainer.setup_lora(
    r=16,              # LoRA rank (8, 16, 32, 64)
    lora_alpha=32,     # LoRA alpha (usually 2*r)
    lora_dropout=0.05  # Dropout rate
)
```

## 💾 Memory Management

### For Limited GPU Memory

1. **Reduce batch size**:
   ```python
   batch_size=2  # Instead of 4
   gradient_accumulation_steps=8  # Instead of 4
   ```

2. **Reduce max sequence length**:
   ```python
   max_length=256  # Instead of 512
   ```

3. **Use smaller model**:
   ```python
   model_name = "meta-llama/Llama-2-7b-hf"  # Instead of 13B
   ```

4. **Enable gradient checkpointing**:
   ```python
   model.gradient_checkpointing_enable()
   ```

## 📈 Evaluation Metrics

The evaluation script computes:

1. **ROUGE Scores**: Measures overlap between generated and reference summaries
   - ROUGE-1: Unigram overlap
   - ROUGE-2: Bigram overlap
   - ROUGE-L: Longest common subsequence

2. **BERTScore**: Semantic similarity using BERT embeddings
   - Precision: How much of prediction is relevant
   - Recall: How much of reference is covered
   - F1: Harmonic mean

3. **Text Statistics**: Average lengths and other metrics

## 🔍 Troubleshooting

### Issue: Out of Memory (OOM)

**Solution**:
- Reduce batch size
- Reduce max_length
- Use 4-bit quantization (already enabled)
- Clear cache: `torch.cuda.empty_cache()`

### Issue: Model Download Fails

**Solution**:
- Ensure internet is enabled in Kaggle settings
- Try a different model
- Use Hugging Face token for gated models

### Issue: Slow Training

**Solution**:
- Reduce dataset size for testing
- Use smaller model
- Increase batch size if memory allows
- Enable mixed precision (already enabled)

### Issue: Poor Results

**Solution**:
- Increase training epochs
- Adjust learning rate
- Try different prompt format
- Increase LoRA rank
- Use more training data

## 📝 Customization Guide

### Custom Prompt Format

Edit in `04_model_training.py` and `05_model_evaluation.py`:

```python
def create_prompt(self, input_text, target_summary=None):
    prompt = f"""[Your custom prompt format here]
    
Input: {input_text}
Output: {target_summary if target_summary else ''}"""
    return prompt
```

### Add More Datasets

In `03_data_preprocessing.py`:

```python
# Add your custom dataset processor
class CustomDatasetProcessor:
    def process(self):
        # Your processing logic
        return df

# Combine with existing datasets
datasets = {
    'mimic': mimic_data,
    'pmc': pmc_data,
    'i2b2': i2b2_data,
    'custom': custom_data,  # Add here
}

weights = {
    'mimic': 0.4,
    'pmc': 0.3,
    'i2b2': 0.2,
    'custom': 0.1,  # Add weight
}
```

### Custom Evaluation Metrics

In `05_model_evaluation.py`:

```python
def compute_custom_metrics(self, predictions, references):
    # Add your custom metrics
    from sklearn.metrics import accuracy_score
    
    # Example: Extract diagnosis and compute accuracy
    # ... your logic here
    
    return custom_metrics
```

## 🎓 Best Practices

1. **Start Small**: Test with a small subset of data first
2. **Save Checkpoints**: Training can take hours, save frequently
3. **Monitor GPU**: Use `nvidia-smi` to monitor GPU usage
4. **Version Control**: Save different versions of your notebook
5. **Document Changes**: Keep notes on what works and what doesn't
6. **Validate Data**: Always check data quality before training
7. **Cross-Validate**: Use k-fold cross-validation for robust results

## 📚 Additional Resources

### Documentation
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PEFT (LoRA) Documentation](https://huggingface.co/docs/peft)
- [MIMIC-III Documentation](https://mimic.mit.edu/)

### Papers
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Medical LLM Survey](https://arxiv.org/pdf/2406.03712)

### Tutorials
- [Fine-tuning LLMs with LoRA](https://huggingface.co/blog/lora)
- [Medical NLP with Transformers](https://huggingface.co/blog/bio-medical-nlp)

## 🤝 Contributing

To extend this project:

1. Add new datasets in `03_data_preprocessing.py`
2. Implement new models in `04_model_training.py`
3. Add evaluation metrics in `05_model_evaluation.py`
4. Create visualizations for analysis
5. Document your changes

## 📧 Support

For issues or questions:
1. Check the troubleshooting section
2. Review the comprehensive guide: `MEDICAL_LLM_SETUP_GUIDE.md`
3. Check Kaggle forums for similar issues
4. Review Hugging Face documentation

## 🎯 Next Steps

After completing the basic pipeline:

1. **Compare Multiple Models**: Train LLaMA, Mistral, and BioGPT
2. **Hyperparameter Tuning**: Experiment with different configurations
3. **Cross-Dataset Evaluation**: Test on each dataset separately
4. **Error Analysis**: Analyze failure cases
5. **Deployment**: Create inference API or demo
6. **Documentation**: Write final report with findings

## ⚠️ Important Notes

1. **Data Privacy**: All datasets are de-identified, but always handle medical data carefully
2. **Computational Cost**: Training can take 2-6 hours on Kaggle GPU
3. **GPU Hours**: Kaggle provides limited GPU hours per week
4. **Model Licensing**: Check license for commercial use
5. **Reproducibility**: Set random seeds for reproducible results

## ✅ Checklist

- [ ] Environment setup complete
- [ ] Datasets added and verified
- [ ] Data exploration done
- [ ] Data preprocessing complete
- [ ] Model training started
- [ ] Training completed successfully
- [ ] Evaluation metrics computed
- [ ] Results analyzed and documented
- [ ] Final report written

---

**Good luck with your medical LLM fine-tuning project! 🚀**
