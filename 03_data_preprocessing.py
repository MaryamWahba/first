"""
Medical LLM Fine-tuning - Step 3: Data Preprocessing
Preprocess and prepare datasets for training
"""

import pandas as pd
import numpy as np
import re
import spacy
import nltk
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except:
    print("⚠ spaCy model not found. Run: python -m spacy download en_core_web_sm")
    nlp = None


class MedicalTextPreprocessor:
    """Preprocessor for medical clinical text"""
    
    def __init__(self):
        self.nlp = nlp
        
    def deidentify_text(self, text):
        """Remove PHI (Protected Health Information) from clinical text"""
        if pd.isna(text) or text == '':
            return ""
        
        text = str(text)
        
        # Remove dates (various formats)
        text = re.sub(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b', '[DATE]', text)
        text = re.sub(r'\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b', '[DATE]', text)
        text = re.sub(r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b', '[DATE]', text, flags=re.IGNORECASE)
        
        # Remove times
        text = re.sub(r'\b\d{1,2}:\d{2}(:\d{2})?\s*(AM|PM|am|pm)?\b', '[TIME]', text)
        
        # Remove phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', text)
        text = re.sub(r'\(\d{3}\)\s*\d{3}[-.]?\d{4}\b', '[PHONE]', text)
        
        # Remove SSN
        text = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[SSN]', text)
        
        # Remove email addresses
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
        
        # Remove ages > 89 (HIPAA requirement)
        text = re.sub(r'\b(9[0-9]|[1-9]\d{2,})\s*year', '[AGE] year', text, flags=re.IGNORECASE)
        text = re.sub(r'\b(9[0-9]|[1-9]\d{2,})\s*y\.?o\.?', '[AGE] y.o.', text, flags=re.IGNORECASE)
        
        # Remove medical record numbers (MRN)
        text = re.sub(r'\bMRN:?\s*\d+\b', '[MRN]', text, flags=re.IGNORECASE)
        text = re.sub(r'\b(medical record|record number):?\s*\d+\b', '[MRN]', text, flags=re.IGNORECASE)
        
        # Use spaCy to detect and remove person names (if available)
        if self.nlp and len(text) < 100000:  # Limit for performance
            try:
                doc = self.nlp(text)
                for ent in doc.ents:
                    if ent.label_ == "PERSON":
                        text = text.replace(ent.text, '[NAME]')
            except:
                pass  # Skip if spaCy fails
        
        # Remove common name patterns
        text = re.sub(r'\b(Dr|Mr|Mrs|Ms|Miss)\.?\s+[A-Z][a-z]+\b', '[NAME]', text)
        
        return text
    
    def clean_clinical_text(self, text):
        """Clean and normalize clinical text"""
        if pd.isna(text) or text == '':
            return ""
        
        text = str(text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n+', ' ', text)
        
        # Remove special characters but keep medical notation
        # Keep: letters, numbers, spaces, hyphens, periods, slashes, parentheses
        text = re.sub(r'[^\w\s\-\./\(\)]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove very short tokens (< 2 chars) except common medical abbreviations
        medical_abbrev = {
            'bp', 'hr', 'rr', 'o2', 'iv', 'po', 'im', 'sc', 'mg', 'ml', 'kg',
            'cm', 'mm', 'hg', 'wbc', 'rbc', 'hb', 'pt', 'er', 'icu', 'or'
        }
        tokens = text.split()
        tokens = [t for t in tokens if len(t) >= 2 or t in medical_abbrev]
        text = ' '.join(tokens)
        
        return text
    
    def process_text(self, text):
        """Full preprocessing pipeline"""
        # First deidentify
        text = self.deidentify_text(text)
        # Then clean
        text = self.clean_clinical_text(text)
        return text


class MIMICPreprocessor:
    """Preprocessor for MIMIC-III dataset"""
    
    def __init__(self, mimic_path="/kaggle/input/mimic-iii-demo"):
        self.mimic_path = mimic_path
        self.text_preprocessor = MedicalTextPreprocessor()
    
    def load_tables(self):
        """Load MIMIC-III tables"""
        print("Loading MIMIC-III tables...")
        
        tables = {}
        
        try:
            noteevents_path = next(Path(self.mimic_path).rglob("NOTEEVENTS.csv"), None)
            if noteevents_path:
                tables['noteevents'] = pd.read_csv(noteevents_path)
                print(f"✓ Loaded {len(tables['noteevents'])} notes")
            
            diagnoses_path = next(Path(self.mimic_path).rglob("DIAGNOSES_ICD.csv"), None)
            if diagnoses_path:
                tables['diagnoses'] = pd.read_csv(diagnoses_path)
                print(f"✓ Loaded {len(tables['diagnoses'])} diagnoses")
            
            admissions_path = next(Path(self.mimic_path).rglob("ADMISSIONS.csv"), None)
            if admissions_path:
                tables['admissions'] = pd.read_csv(admissions_path)
                print(f"✓ Loaded {len(tables['admissions'])} admissions")
            
            d_icd_diagnoses_path = next(Path(self.mimic_path).rglob("D_ICD_DIAGNOSES.csv"), None)
            if d_icd_diagnoses_path:
                tables['d_icd_diagnoses'] = pd.read_csv(d_icd_diagnoses_path)
                print(f"✓ Loaded {len(tables['d_icd_diagnoses'])} ICD diagnosis descriptions")
        
        except Exception as e:
            print(f"⚠ Error loading tables: {e}")
        
        return tables
    
    def create_summarization_dataset(self, tables):
        """Create dataset for summarization task"""
        print("\nCreating summarization dataset from MIMIC-III...")
        
        noteevents = tables.get('noteevents')
        diagnoses = tables.get('diagnoses')
        admissions = tables.get('admissions')
        d_icd = tables.get('d_icd_diagnoses')
        
        if noteevents is None or admissions is None:
            print("⚠ Required tables not found")
            return pd.DataFrame()
        
        # Merge notes with admissions to get diagnosis
        merged = noteevents.merge(
            admissions[['HADM_ID', 'DIAGNOSIS']], 
            on='HADM_ID', 
            how='left'
        )
        
        # If we have ICD codes, merge those too
        if diagnoses is not None and d_icd is not None:
            # Get primary diagnosis for each admission
            primary_diag = diagnoses.groupby('HADM_ID').first().reset_index()
            primary_diag = primary_diag.merge(
                d_icd[['ICD9_CODE', 'SHORT_TITLE', 'LONG_TITLE']],
                on='ICD9_CODE',
                how='left'
            )
            merged = merged.merge(
                primary_diag[['HADM_ID', 'SHORT_TITLE', 'LONG_TITLE']],
                on='HADM_ID',
                how='left'
            )
        
        # Filter for relevant note categories
        relevant_categories = [
            'Discharge summary', 'Radiology', 'Physician ', 
            'Nursing/other', 'Echo', 'ECG'
        ]
        merged = merged[merged['CATEGORY'].isin(relevant_categories)]
        
        print(f"Processing {len(merged)} notes...")
        
        # Create dataset
        dataset = []
        for idx, row in tqdm(merged.iterrows(), total=len(merged)):
            # Process input text
            input_text = self.text_preprocessor.process_text(row['TEXT'])
            
            # Create target summary from diagnosis
            target_parts = []
            if pd.notna(row.get('DIAGNOSIS')):
                target_parts.append(str(row['DIAGNOSIS']))
            if pd.notna(row.get('SHORT_TITLE')):
                target_parts.append(str(row['SHORT_TITLE']))
            
            target = ' | '.join(target_parts)
            target = self.text_preprocessor.clean_clinical_text(target)
            
            # Quality filters
            if len(input_text) > 100 and len(target) > 10:
                dataset.append({
                    'input_text': input_text,
                    'target_summary': target,
                    'category': row['CATEGORY'],
                    'hadm_id': row['HADM_ID'],
                    'source': 'mimic'
                })
        
        df = pd.DataFrame(dataset)
        print(f"✓ Created {len(df)} examples from MIMIC-III")
        
        return df


class DatasetCombiner:
    """Combine and split multiple datasets"""
    
    def __init__(self):
        pass
    
    def combine_datasets(self, datasets_dict, weights=None):
        """
        Combine multiple datasets with optional weighting
        
        Args:
            datasets_dict: {'mimic': df1, 'pmc': df2, 'i2b2': df3}
            weights: {'mimic': 0.5, 'pmc': 0.3, 'i2b2': 0.2}
        """
        print("\nCombining datasets...")
        
        if weights is None:
            weights = {k: 1.0/len(datasets_dict) for k in datasets_dict.keys()}
        
        # Filter out empty datasets
        datasets_dict = {k: v for k, v in datasets_dict.items() if len(v) > 0}
        
        if not datasets_dict:
            print("⚠ No valid datasets to combine")
            return pd.DataFrame()
        
        # Sample from each dataset according to weights
        combined_data = []
        total_samples = sum(len(df) for df in datasets_dict.values())
        
        for name, df in datasets_dict.items():
            n_samples = int(total_samples * weights.get(name, 1.0/len(datasets_dict)))
            
            if len(df) > n_samples:
                sampled = df.sample(n=n_samples, random_state=42)
                print(f"  - {name}: sampled {n_samples} from {len(df)}")
            else:
                sampled = df
                print(f"  - {name}: using all {len(df)} samples")
            
            if 'source' not in sampled.columns:
                sampled['source'] = name
            
            combined_data.append(sampled)
        
        combined_df = pd.concat(combined_data, ignore_index=True)
        
        # Shuffle
        combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"✓ Combined dataset: {len(combined_df)} total samples")
        print(f"\nSource distribution:")
        print(combined_df['source'].value_counts())
        
        return combined_df
    
    def create_splits(self, df, train_size=0.8, val_size=0.1, test_size=0.1):
        """Split dataset into train/val/test"""
        print(f"\nSplitting dataset (train={train_size}, val={val_size}, test={test_size})...")
        
        # First split: train vs (val + test)
        train_df, temp_df = train_test_split(
            df, 
            test_size=(val_size + test_size), 
            random_state=42,
            stratify=df['source'] if 'source' in df.columns else None
        )
        
        # Second split: val vs test
        val_ratio = val_size / (val_size + test_size)
        val_df, test_df = train_test_split(
            temp_df, 
            test_size=(1 - val_ratio), 
            random_state=42,
            stratify=temp_df['source'] if 'source' in temp_df.columns else None
        )
        
        print(f"✓ Train: {len(train_df)} samples")
        print(f"✓ Val: {len(val_df)} samples")
        print(f"✓ Test: {len(test_df)} samples")
        
        if 'source' in df.columns:
            print(f"\nTrain source distribution:")
            print(train_df['source'].value_counts())
        
        return train_df, val_df, test_df
    
    def save_datasets(self, train_df, val_df, test_df, output_dir='/kaggle/working'):
        """Save preprocessed datasets"""
        print(f"\nSaving datasets to {output_dir}...")
        
        # Save as CSV
        train_df.to_csv(f'{output_dir}/train_data.csv', index=False)
        val_df.to_csv(f'{output_dir}/val_data.csv', index=False)
        test_df.to_csv(f'{output_dir}/test_data.csv', index=False)
        print("✓ Saved CSV files")
        
        # Save as JSON (for Hugging Face datasets)
        train_df.to_json(f'{output_dir}/train_data.json', orient='records', lines=True)
        val_df.to_json(f'{output_dir}/val_data.json', orient='records', lines=True)
        test_df.to_json(f'{output_dir}/test_data.json', orient='records', lines=True)
        print("✓ Saved JSON files")
        
        # Save statistics
        stats = {
            'train_size': len(train_df),
            'val_size': len(val_df),
            'test_size': len(test_df),
            'total_size': len(train_df) + len(val_df) + len(test_df),
        }
        
        if 'source' in train_df.columns:
            stats['train_sources'] = train_df['source'].value_counts().to_dict()
            stats['val_sources'] = val_df['source'].value_counts().to_dict()
            stats['test_sources'] = test_df['source'].value_counts().to_dict()
        
        import json
        with open(f'{output_dir}/dataset_stats.json', 'w') as f:
            json.dump(stats, f, indent=2)
        print("✓ Saved statistics")
        
        print("\n✓ All datasets saved successfully!")


def main():
    """Main preprocessing function"""
    
    print("=" * 80)
    print("Medical LLM Fine-tuning - Data Preprocessing")
    print("=" * 80)
    
    # Process MIMIC-III
    mimic_processor = MIMICPreprocessor()
    mimic_tables = mimic_processor.load_tables()
    mimic_data = mimic_processor.create_summarization_dataset(mimic_tables)
    
    # TODO: Add PMC-Patients and i2b2 processing here
    # For now, we'll just use MIMIC-III
    
    # Combine datasets
    datasets = {
        'mimic': mimic_data,
        # 'pmc': pmc_data,  # Add when available
        # 'i2b2': i2b2_data,  # Add when available
    }
    
    weights = {
        'mimic': 1.0,  # Adjust when adding more datasets
        # 'pmc': 0.3,
        # 'i2b2': 0.2,
    }
    
    combiner = DatasetCombiner()
    combined_df = combiner.combine_datasets(datasets, weights)
    
    # Create splits
    train_df, val_df, test_df = combiner.create_splits(combined_df)
    
    # Save datasets
    combiner.save_datasets(train_df, val_df, test_df)
    
    print("\n" + "=" * 80)
    print("Data Preprocessing Complete!")
    print("=" * 80)
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    train_df, val_df, test_df = main()
