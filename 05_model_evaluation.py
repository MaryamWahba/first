"""
Medical LLM Fine-tuning - Step 5: Model Evaluation
Evaluate trained model on test set with comprehensive metrics
"""

import torch
import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from evaluate import load
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import json


class MedicalLLMEvaluator:
    """Evaluator for medical LLM"""
    
    def __init__(self, model_path, base_model_name="meta-llama/Llama-2-7b-hf"):
        self.model_path = model_path
        self.base_model_name = base_model_name
        self.model = None
        self.tokenizer = None
        
        # Load evaluation metrics
        self.rouge = load("rouge")
        self.bertscore = load("bertscore")
    
    def load_model(self):
        """Load trained model"""
        print(f"\nLoading model from: {self.model_path}")
        print("=" * 80)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print("✓ Tokenizer loaded")
        
        # Load base model
        print("Loading base model...")
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        
        # Load LoRA weights
        print("Loading LoRA weights...")
        self.model = PeftModel.from_pretrained(base_model, self.model_path)
        self.model.eval()
        
        print("✓ Model loaded successfully")
        
        return self.model, self.tokenizer
    
    def create_prompt(self, input_text):
        """Create prompt for inference"""
        prompt = f"""### Instruction:
You are a medical AI assistant. Summarize the following clinical note and extract the primary diagnosis.

### Clinical Note:
{input_text[:2000]}

### Response:
"""
        return prompt
    
    def generate_summary(self, input_text, max_length=256, temperature=0.7, top_p=0.9):
        """Generate summary for a clinical note"""
        prompt = self.create_prompt(input_text)
        
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_return_sequences=1,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the response part
        if "### Response:" in generated_text:
            response = generated_text.split("### Response:")[-1].strip()
        else:
            response = generated_text
        
        return response
    
    def evaluate_on_dataset(self, test_df, max_samples=None):
        """Evaluate model on test dataset"""
        print("\nEvaluating on test dataset...")
        print("=" * 80)
        
        if max_samples:
            test_df = test_df.head(max_samples)
        
        predictions = []
        references = []
        
        print(f"Generating predictions for {len(test_df)} samples...")
        
        for idx, row in tqdm(test_df.iterrows(), total=len(test_df)):
            try:
                pred = self.generate_summary(row['input_text'])
                predictions.append(pred)
                references.append(row['target_summary'])
            except Exception as e:
                print(f"⚠ Error on sample {idx}: {e}")
                predictions.append("")
                references.append(row['target_summary'])
        
        print("✓ Predictions generated")
        
        # Compute metrics
        print("\nComputing metrics...")
        metrics = self.compute_metrics(predictions, references)
        
        return metrics, predictions, references
    
    def compute_metrics(self, predictions, references):
        """Compute evaluation metrics"""
        metrics = {}
        
        # ROUGE scores
        print("Computing ROUGE scores...")
        rouge_results = self.rouge.compute(
            predictions=predictions,
            references=references,
            use_stemmer=True
        )
        
        metrics['rouge1'] = rouge_results['rouge1']
        metrics['rouge2'] = rouge_results['rouge2']
        metrics['rougeL'] = rouge_results['rougeL']
        
        # BERTScore (sample for speed)
        print("Computing BERTScore...")
        sample_size = min(100, len(predictions))
        bert_results = self.bertscore.compute(
            predictions=predictions[:sample_size],
            references=references[:sample_size],
            lang="en",
            model_type="microsoft/deberta-base-mnli"
        )
        
        metrics['bertscore_precision'] = np.mean(bert_results['precision'])
        metrics['bertscore_recall'] = np.mean(bert_results['recall'])
        metrics['bertscore_f1'] = np.mean(bert_results['f1'])
        
        # Additional metrics
        metrics['avg_pred_length'] = np.mean([len(p.split()) for p in predictions])
        metrics['avg_ref_length'] = np.mean([len(r.split()) for r in references])
        
        return metrics
    
    def print_metrics(self, metrics):
        """Print evaluation metrics"""
        print("\n" + "=" * 80)
        print("EVALUATION RESULTS")
        print("=" * 80)
        
        print("\nROUGE Scores:")
        print(f"  ROUGE-1: {metrics['rouge1']:.4f}")
        print(f"  ROUGE-2: {metrics['rouge2']:.4f}")
        print(f"  ROUGE-L: {metrics['rougeL']:.4f}")
        
        print("\nBERTScore:")
        print(f"  Precision: {metrics['bertscore_precision']:.4f}")
        print(f"  Recall: {metrics['bertscore_recall']:.4f}")
        print(f"  F1: {metrics['bertscore_f1']:.4f}")
        
        print("\nText Statistics:")
        print(f"  Avg Prediction Length: {metrics['avg_pred_length']:.1f} words")
        print(f"  Avg Reference Length: {metrics['avg_ref_length']:.1f} words")
    
    def save_results(self, metrics, predictions, references, test_df, output_dir='/kaggle/working'):
        """Save evaluation results"""
        print(f"\nSaving results to {output_dir}...")
        
        # Save metrics
        with open(f'{output_dir}/evaluation_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        print("✓ Saved metrics")
        
        # Save predictions
        results_df = test_df.copy()
        results_df['prediction'] = predictions
        results_df['reference'] = references
        results_df.to_csv(f'{output_dir}/predictions.csv', index=False)
        print("✓ Saved predictions")
        
        # Create visualization
        self.create_visualizations(metrics, output_dir)
    
    def create_visualizations(self, metrics, output_dir):
        """Create visualization plots"""
        print("Creating visualizations...")
        
        # Metrics bar plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # ROUGE scores
        rouge_metrics = {
            'ROUGE-1': metrics['rouge1'],
            'ROUGE-2': metrics['rouge2'],
            'ROUGE-L': metrics['rougeL']
        }
        axes[0].bar(rouge_metrics.keys(), rouge_metrics.values(), color='skyblue')
        axes[0].set_title('ROUGE Scores')
        axes[0].set_ylabel('Score')
        axes[0].set_ylim(0, 1)
        
        # BERTScore
        bert_metrics = {
            'Precision': metrics['bertscore_precision'],
            'Recall': metrics['bertscore_recall'],
            'F1': metrics['bertscore_f1']
        }
        axes[1].bar(bert_metrics.keys(), bert_metrics.values(), color='lightcoral')
        axes[1].set_title('BERTScore')
        axes[1].set_ylabel('Score')
        axes[1].set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/evaluation_metrics.png', dpi=300)
        print("✓ Saved visualization")
    
    def show_sample_predictions(self, test_df, predictions, references, n_samples=5):
        """Show sample predictions"""
        print("\n" + "=" * 80)
        print("SAMPLE PREDICTIONS")
        print("=" * 80)
        
        for i in range(min(n_samples, len(predictions))):
            print(f"\n{'=' * 80}")
            print(f"Sample {i+1}")
            print(f"{'=' * 80}")
            
            print(f"\nInput (first 300 chars):")
            print(test_df.iloc[i]['input_text'][:300] + "...")
            
            print(f"\nGround Truth:")
            print(references[i])
            
            print(f"\nPrediction:")
            print(predictions[i])
            
            # Compute individual ROUGE score
            rouge_score = self.rouge.compute(
                predictions=[predictions[i]],
                references=[references[i]]
            )
            print(f"\nROUGE-L: {rouge_score['rougeL']:.4f}")


def main():
    """Main evaluation function"""
    
    print("=" * 80)
    print("Medical LLM Fine-tuning - Model Evaluation")
    print("=" * 80)
    
    # Check GPU
    print(f"\nGPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load test data
    print("\nLoading test data...")
    test_df = pd.read_csv('/kaggle/working/test_data.csv')
    print(f"✓ Test set: {len(test_df)} samples")
    
    # Initialize evaluator
    evaluator = MedicalLLMEvaluator(
        model_path="/kaggle/working/results/final_model",
        base_model_name="meta-llama/Llama-2-7b-hf"  # Change to match your training
    )
    
    # Load model
    model, tokenizer = evaluator.load_model()
    
    # Evaluate on test set
    # Use max_samples to limit evaluation for speed (remove for full evaluation)
    metrics, predictions, references = evaluator.evaluate_on_dataset(
        test_df,
        max_samples=100  # Remove or increase for full evaluation
    )
    
    # Print metrics
    evaluator.print_metrics(metrics)
    
    # Save results
    evaluator.save_results(metrics, predictions, references, test_df)
    
    # Show sample predictions
    evaluator.show_sample_predictions(test_df, predictions, references, n_samples=3)
    
    print("\n" + "=" * 80)
    print("Evaluation Complete!")
    print("=" * 80)
    
    return metrics, predictions, references


if __name__ == "__main__":
    metrics, predictions, references = main()
