"""
Medical LLM Fine-tuning - Step 4: Model Training
Train LLM with LoRA/QLoRA for medical summarization
"""

import torch
import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import numpy as np
from tqdm import tqdm


class MedicalLLMTrainer:
    """Trainer for medical LLM fine-tuning"""
    
    def __init__(
        self,
        model_name="meta-llama/Llama-2-7b-hf",
        max_length=512,
        use_4bit=True
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.use_4bit = use_4bit
        self.tokenizer = None
        self.model = None
        
    def load_model_and_tokenizer(self):
        """Load model and tokenizer with quantization"""
        print(f"\nLoading model: {self.model_name}")
        print("=" * 80)
        
        # Configure quantization
        if self.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            print("✓ Using 4-bit quantization")
        else:
            bnb_config = None
        
        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        
        # Set padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        print(f"✓ Tokenizer loaded (vocab size: {len(self.tokenizer)})")
        
        # Load model
        print("Loading model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16 if not self.use_4bit else None,
        )
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"✓ Model loaded ({total_params / 1e9:.2f}B parameters)")
        
        return self.model, self.tokenizer
    
    def create_prompt(self, input_text, target_summary=None):
        """Create instruction-following prompt"""
        prompt = f"""### Instruction:
You are a medical AI assistant. Summarize the following clinical note and extract the primary diagnosis.

### Clinical Note:
{input_text[:2000]}

### Response:
"""
        if target_summary:
            prompt += target_summary
        
        return prompt
    
    def prepare_datasets(self, train_df, val_df, test_df=None):
        """Prepare datasets for training"""
        print("\nPreparing datasets...")
        print("=" * 80)
        
        def tokenize_function(examples):
            """Tokenize examples"""
            # Create prompts
            prompts = []
            for i in range(len(examples['input_text'])):
                prompt = self.create_prompt(
                    examples['input_text'][i],
                    examples['target_summary'][i]
                )
                prompts.append(prompt)
            
            # Tokenize
            tokenized = self.tokenizer(
                prompts,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt"
            )
            
            # Create labels (same as input_ids for causal LM)
            tokenized["labels"] = tokenized["input_ids"].clone()
            
            return tokenized
        
        # Convert to HuggingFace datasets
        train_dataset = Dataset.from_pandas(train_df)
        val_dataset = Dataset.from_pandas(val_df)
        
        print(f"Train dataset: {len(train_dataset)} examples")
        print(f"Val dataset: {len(val_dataset)} examples")
        
        # Tokenize
        print("\nTokenizing datasets...")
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
        
        print(f"✓ Tokenized train: {len(train_tokenized)} examples")
        print(f"✓ Tokenized val: {len(val_tokenized)} examples")
        
        # Test dataset (optional)
        test_tokenized = None
        if test_df is not None:
            test_dataset = Dataset.from_pandas(test_df)
            test_tokenized = test_dataset.map(
                tokenize_function,
                batched=True,
                batch_size=100,
                remove_columns=test_dataset.column_names,
                desc="Tokenizing test"
            )
            print(f"✓ Tokenized test: {len(test_tokenized)} examples")
        
        return train_tokenized, val_tokenized, test_tokenized
    
    def setup_lora(self, r=16, lora_alpha=32, lora_dropout=0.05):
        """Setup LoRA configuration"""
        print("\nSetting up LoRA...")
        print("=" * 80)
        
        # Prepare model for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)
        
        # Configure LoRA
        # Target modules depend on the model architecture
        # For LLaMA: q_proj, k_proj, v_proj, o_proj
        # For Mistral: similar
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        
        lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        print(f"LoRA config:")
        print(f"  - r: {r}")
        print(f"  - alpha: {lora_alpha}")
        print(f"  - dropout: {lora_dropout}")
        print(f"  - target modules: {target_modules}")
        
        # Apply LoRA
        self.model = get_peft_model(self.model, lora_config)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        
        print(f"\n✓ LoRA applied:")
        print(f"  - Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
        print(f"  - Total params: {total_params:,}")
        
        return self.model
    
    def train(
        self,
        train_dataset,
        val_dataset,
        output_dir="/kaggle/working/results",
        num_epochs=3,
        batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_steps=100,
        logging_steps=10,
        eval_steps=100,
        save_steps=200,
        use_wandb=False
    ):
        """Train the model"""
        print("\nStarting training...")
        print("=" * 80)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            weight_decay=0.01,
            warmup_steps=warmup_steps,
            logging_steps=logging_steps,
            evaluation_strategy="steps",
            eval_steps=eval_steps,
            save_strategy="steps",
            save_steps=save_steps,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            fp16=True,
            report_to="wandb" if use_wandb else "none",
            run_name="medical-llm-training",
            remove_unused_columns=False,
        )
        
        print("Training configuration:")
        print(f"  - Epochs: {num_epochs}")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Gradient accumulation: {gradient_accumulation_steps}")
        print(f"  - Effective batch size: {batch_size * gradient_accumulation_steps}")
        print(f"  - Learning rate: {learning_rate}")
        print(f"  - Warmup steps: {warmup_steps}")
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
        )
        
        # Train
        print("\n🚀 Starting training...")
        trainer.train()
        
        print("\n✓ Training complete!")
        
        # Save final model
        final_model_path = f"{output_dir}/final_model"
        trainer.save_model(final_model_path)
        self.tokenizer.save_pretrained(final_model_path)
        
        print(f"✓ Model saved to: {final_model_path}")
        
        return trainer


def main():
    """Main training function"""
    
    print("=" * 80)
    print("Medical LLM Fine-tuning - Model Training")
    print("=" * 80)
    
    # Check GPU
    print(f"\nGPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load preprocessed data
    print("\nLoading preprocessed data...")
    train_df = pd.read_csv('/kaggle/working/train_data.csv')
    val_df = pd.read_csv('/kaggle/working/val_data.csv')
    test_df = pd.read_csv('/kaggle/working/test_data.csv')
    
    print(f"✓ Train: {len(train_df)} samples")
    print(f"✓ Val: {len(val_df)} samples")
    print(f"✓ Test: {len(test_df)} samples")
    
    # Initialize trainer
    # Note: You may need to change the model name based on what's available
    # Options: "meta-llama/Llama-2-7b-hf", "mistralai/Mistral-7B-v0.1"
    trainer = MedicalLLMTrainer(
        model_name="meta-llama/Llama-2-7b-hf",  # Change as needed
        max_length=512,
        use_4bit=True
    )
    
    # Load model and tokenizer
    model, tokenizer = trainer.load_model_and_tokenizer()
    
    # Prepare datasets
    train_dataset, val_dataset, test_dataset = trainer.prepare_datasets(
        train_df, val_df, test_df
    )
    
    # Setup LoRA
    model = trainer.setup_lora(r=16, lora_alpha=32, lora_dropout=0.05)
    
    # Train
    trained_model = trainer.train(
        train_dataset,
        val_dataset,
        output_dir="/kaggle/working/results",
        num_epochs=3,
        batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        use_wandb=False  # Set to True if you want to use Weights & Biases
    )
    
    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)
    
    return trained_model


if __name__ == "__main__":
    trained_model = main()
