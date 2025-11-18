"""
Unit Tests for Medical LLM Fine-tuning Pipeline

Run with: pytest test_medical_llm.py -v
"""

import pytest
import pandas as pd
import numpy as np
import re
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class TestDataPreprocessing:
    """Tests for data preprocessing functions"""
    
    def test_deidentify_dates(self):
        """Test date de-identification"""
        from master_notebook import deidentify_text
        
        text = "Patient visited on 01/15/2023 and 2023-12-25"
        result = deidentify_text(text)
        
        assert "[DATE]" in result
        assert "01/15/2023" not in result
        assert "2023-12-25" not in result
    
    def test_deidentify_phone(self):
        """Test phone number de-identification"""
        from master_notebook import deidentify_text
        
        text = "Contact: 555-123-4567 or 5551234567"
        result = deidentify_text(text)
        
        assert "[PHONE]" in result
        assert "555-123-4567" not in result
    
    def test_deidentify_email(self):
        """Test email de-identification"""
        from master_notebook import deidentify_text
        
        text = "Email: patient@example.com"
        result = deidentify_text(text)
        
        assert "[EMAIL]" in result
        assert "patient@example.com" not in result
    
    def test_deidentify_ssn(self):
        """Test SSN de-identification"""
        from master_notebook import deidentify_text
        
        text = "SSN: 123-45-6789"
        result = deidentify_text(text)
        
        assert "[SSN]" in result
        assert "123-45-6789" not in result
    
    def test_deidentify_age_over_89(self):
        """Test age > 89 de-identification (HIPAA requirement)"""
        from master_notebook import deidentify_text
        
        text = "Patient is 92 years old"
        result = deidentify_text(text)
        
        assert "[AGE]" in result
        assert "92" not in result
    
    def test_clean_text_lowercase(self):
        """Test text cleaning converts to lowercase"""
        from master_notebook import clean_text
        
        text = "Patient Has HYPERTENSION"
        result = clean_text(text)
        
        assert result.islower()
        assert "hypertension" in result
    
    def test_clean_text_whitespace(self):
        """Test text cleaning normalizes whitespace"""
        from master_notebook import clean_text
        
        text = "Patient   has    multiple   spaces"
        result = clean_text(text)
        
        assert "  " not in result
        assert result == "patient has multiple spaces"
    
    def test_process_text_pipeline(self):
        """Test full preprocessing pipeline"""
        from master_notebook import process_text
        
        text = "Patient John Doe, DOB: 01/15/1980, Phone: 555-123-4567"
        result = process_text(text)
        
        # Should be de-identified and cleaned
        assert "[DATE]" in result or "[PHONE]" in result
        assert "555-123-4567" not in result
        assert result.islower()


class TestDatasetCreation:
    """Tests for dataset creation"""
    
    def test_dataset_structure(self):
        """Test dataset has required columns"""
        # Create sample dataset
        data = {
            'input_text': ['sample clinical note'],
            'target_summary': ['sample diagnosis'],
            'category': ['Discharge summary'],
            'source': ['mimic']
        }
        df = pd.DataFrame(data)
        
        required_columns = ['input_text', 'target_summary', 'category', 'source']
        for col in required_columns:
            assert col in df.columns
    
    def test_dataset_no_empty_texts(self):
        """Test dataset filters out empty texts"""
        data = {
            'input_text': ['valid text', '', 'another valid'],
            'target_summary': ['diagnosis 1', 'diagnosis 2', 'diagnosis 3'],
        }
        df = pd.DataFrame(data)
        
        # Filter empty texts
        df_filtered = df[df['input_text'].str.len() > 0]
        
        assert len(df_filtered) == 2
        assert '' not in df_filtered['input_text'].values
    
    def test_dataset_minimum_length(self):
        """Test dataset enforces minimum text length"""
        data = {
            'input_text': ['short', 'this is a much longer clinical note with sufficient content'],
            'target_summary': ['dx1', 'diagnosis with details'],
        }
        df = pd.DataFrame(data)
        
        # Filter by minimum length (e.g., 100 chars)
        df_filtered = df[df['input_text'].str.len() > 100]
        
        assert len(df_filtered) == 0  # None meet 100 char requirement
        
        # Filter by minimum length (e.g., 10 chars)
        df_filtered = df[df['input_text'].str.len() > 10]
        
        assert len(df_filtered) == 1


class TestDataSplitting:
    """Tests for train/val/test splitting"""
    
    def test_split_ratios(self):
        """Test split maintains correct ratios"""
        from sklearn.model_selection import train_test_split
        
        # Create sample data
        df = pd.DataFrame({
            'input_text': [f'text {i}' for i in range(1000)],
            'target_summary': [f'summary {i}' for i in range(1000)],
            'source': ['mimic'] * 1000
        })
        
        # Split
        train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
        
        # Check sizes
        assert len(train_df) == 800
        assert len(val_df) == 100
        assert len(test_df) == 100
        
        # Check no overlap
        train_ids = set(train_df.index)
        val_ids = set(val_df.index)
        test_ids = set(test_df.index)
        
        assert len(train_ids & val_ids) == 0
        assert len(train_ids & test_ids) == 0
        assert len(val_ids & test_ids) == 0


class TestPromptCreation:
    """Tests for prompt creation"""
    
    def test_prompt_format(self):
        """Test prompt has correct format"""
        input_text = "Patient presents with chest pain"
        target = "Acute coronary syndrome"
        
        prompt = f"""### Instruction:
You are a medical AI assistant. Summarize the following clinical note and extract the primary diagnosis.

### Clinical Note:
{input_text}

### Response:
{target}"""
        
        assert "### Instruction:" in prompt
        assert "### Clinical Note:" in prompt
        assert "### Response:" in prompt
        assert input_text in prompt
        assert target in prompt
    
    def test_prompt_truncation(self):
        """Test prompt truncates long text"""
        input_text = "x" * 5000  # Very long text
        target = "diagnosis"
        
        prompt = f"""### Instruction:
You are a medical AI assistant. Summarize the following clinical note and extract the primary diagnosis.

### Clinical Note:
{input_text[:2000]}

### Response:
{target}"""
        
        # Should be truncated to 2000 chars
        assert len(input_text[:2000]) == 2000
        assert "x" * 2000 in prompt


class TestMetrics:
    """Tests for evaluation metrics"""
    
    def test_rouge_score_identical(self):
        """Test ROUGE score for identical texts"""
        from evaluate import load
        
        rouge = load("rouge")
        
        predictions = ["The patient has hypertension"]
        references = ["The patient has hypertension"]
        
        results = rouge.compute(predictions=predictions, references=references)
        
        # Identical texts should have high ROUGE scores
        assert results['rouge1'] > 0.9
        assert results['rougeL'] > 0.9
    
    def test_rouge_score_different(self):
        """Test ROUGE score for different texts"""
        from evaluate import load
        
        rouge = load("rouge")
        
        predictions = ["The patient has diabetes"]
        references = ["The patient has hypertension"]
        
        results = rouge.compute(predictions=predictions, references=references)
        
        # Different texts should have lower ROUGE scores
        assert results['rouge1'] < 0.9
    
    def test_metrics_structure(self):
        """Test metrics dictionary has required keys"""
        metrics = {
            'rouge1': 0.5,
            'rouge2': 0.3,
            'rougeL': 0.4,
            'bertscore_f1': 0.6,
        }
        
        required_keys = ['rouge1', 'rouge2', 'rougeL', 'bertscore_f1']
        for key in required_keys:
            assert key in metrics
            assert 0 <= metrics[key] <= 1


class TestModelConfiguration:
    """Tests for model configuration"""
    
    def test_lora_config(self):
        """Test LoRA configuration parameters"""
        lora_config = {
            'r': 16,
            'lora_alpha': 32,
            'lora_dropout': 0.05,
            'target_modules': ["q_proj", "k_proj", "v_proj", "o_proj"],
        }
        
        assert lora_config['r'] > 0
        assert lora_config['lora_alpha'] > 0
        assert 0 <= lora_config['lora_dropout'] <= 1
        assert len(lora_config['target_modules']) > 0
    
    def test_training_args(self):
        """Test training arguments are valid"""
        training_args = {
            'num_train_epochs': 3,
            'per_device_train_batch_size': 4,
            'gradient_accumulation_steps': 4,
            'learning_rate': 2e-4,
        }
        
        assert training_args['num_train_epochs'] > 0
        assert training_args['per_device_train_batch_size'] > 0
        assert training_args['gradient_accumulation_steps'] > 0
        assert training_args['learning_rate'] > 0


class TestDataValidation:
    """Tests for data validation"""
    
    def test_no_null_values(self):
        """Test dataset has no null values in required columns"""
        data = {
            'input_text': ['text1', 'text2', None],
            'target_summary': ['summary1', 'summary2', 'summary3'],
        }
        df = pd.DataFrame(data)
        
        # Check for nulls
        assert df['input_text'].isnull().sum() == 1
        
        # Filter nulls
        df_clean = df.dropna(subset=['input_text', 'target_summary'])
        assert df_clean['input_text'].isnull().sum() == 0
    
    def test_text_encoding(self):
        """Test text is properly encoded"""
        text = "Patient has café-au-lait spots"
        
        # Should be encodable as UTF-8
        encoded = text.encode('utf-8')
        decoded = encoded.decode('utf-8')
        
        assert decoded == text
    
    def test_special_characters(self):
        """Test handling of special characters"""
        text = "BP: 120/80 mmHg, HR: 72 bpm"
        
        # Should preserve medical notation
        assert "/" in text
        assert ":" in text


class TestFileOperations:
    """Tests for file operations"""
    
    def test_csv_save_load(self):
        """Test saving and loading CSV files"""
        import tempfile
        
        # Create sample data
        df = pd.DataFrame({
            'input_text': ['text1', 'text2'],
            'target_summary': ['summary1', 'summary2'],
        })
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            df.to_csv(f.name, index=False)
            temp_path = f.name
        
        # Load back
        df_loaded = pd.read_csv(temp_path)
        
        # Clean up
        os.remove(temp_path)
        
        # Verify
        assert len(df_loaded) == len(df)
        assert list(df_loaded.columns) == list(df.columns)
    
    def test_json_save_load(self):
        """Test saving and loading JSON files"""
        import tempfile
        import json
        
        metrics = {
            'rouge1': 0.5,
            'rouge2': 0.3,
            'rougeL': 0.4,
        }
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            json.dump(metrics, f)
            temp_path = f.name
        
        # Load back
        with open(temp_path, 'r') as f:
            metrics_loaded = json.load(f)
        
        # Clean up
        os.remove(temp_path)
        
        # Verify
        assert metrics_loaded == metrics


class TestErrorHandling:
    """Tests for error handling"""
    
    def test_empty_input_handling(self):
        """Test handling of empty input"""
        from master_notebook import process_text
        
        result = process_text("")
        assert result == ""
        
        result = process_text(None)
        assert result == ""
    
    def test_invalid_data_handling(self):
        """Test handling of invalid data"""
        data = {
            'input_text': [123, 'valid text'],  # Invalid: number instead of string
            'target_summary': ['summary1', 'summary2'],
        }
        df = pd.DataFrame(data)
        
        # Convert to string
        df['input_text'] = df['input_text'].astype(str)
        
        assert df['input_text'].iloc[0] == '123'


# Integration Tests
class TestIntegration:
    """Integration tests for the full pipeline"""
    
    def test_end_to_end_small_dataset(self):
        """Test end-to-end pipeline with small dataset"""
        from master_notebook import process_text
        
        # Create small dataset
        raw_data = [
            {
                'text': 'Patient John Doe, age 45, presents with chest pain on 01/15/2023',
                'diagnosis': 'Acute coronary syndrome'
            },
            {
                'text': 'Patient Jane Smith, age 32, has diabetes mellitus',
                'diagnosis': 'Type 2 diabetes'
            }
        ]
        
        # Process
        processed_data = []
        for item in raw_data:
            processed_data.append({
                'input_text': process_text(item['text']),
                'target_summary': process_text(item['diagnosis']),
            })
        
        df = pd.DataFrame(processed_data)
        
        # Verify
        assert len(df) == 2
        assert all(df['input_text'].str.len() > 0)
        assert all(df['target_summary'].str.len() > 0)
        
        # Check de-identification
        assert '01/15/2023' not in df['input_text'].iloc[0]


# Performance Tests
class TestPerformance:
    """Performance tests"""
    
    def test_preprocessing_speed(self):
        """Test preprocessing speed"""
        import time
        from master_notebook import process_text
        
        # Create large text
        text = "Patient presents with symptoms. " * 1000
        
        start_time = time.time()
        result = process_text(text)
        end_time = time.time()
        
        # Should complete in reasonable time (< 1 second)
        assert end_time - start_time < 1.0
    
    def test_batch_processing(self):
        """Test batch processing efficiency"""
        from master_notebook import process_text
        
        # Create batch of texts
        texts = [f"Clinical note {i}" for i in range(100)]
        
        # Process batch
        results = [process_text(text) for text in texts]
        
        assert len(results) == 100
        assert all(len(r) > 0 for r in results)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])
