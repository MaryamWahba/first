"""
Medical LLM Fine-tuning - Step 2: Data Exploration
Explore and analyze the three datasets
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class DatasetExplorer:
    """Class to explore and analyze medical datasets"""
    
    def __init__(self):
        self.mimic_path = "/kaggle/input/mimic-iii-demo"
        self.pmc_path = "/kaggle/input/pmc-patients"
        self.i2b2_path = "/kaggle/input/i2b2dataset"
        
    def explore_directory_structure(self, path, name):
        """Explore directory structure"""
        print(f"\n{'=' * 80}")
        print(f"{name} - Directory Structure")
        print(f"{'=' * 80}")
        
        if not os.path.exists(path):
            print(f"⚠ Path does not exist: {path}")
            return
        
        file_count = 0
        for root, dirs, files in os.walk(path):
            level = root.replace(path, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f"{indent}{os.path.basename(root)}/")
            
            subindent = ' ' * 2 * (level + 1)
            for file in files[:20]:  # Limit to first 20 files
                print(f"{subindent}{file}")
                file_count += 1
            
            if len(files) > 20:
                print(f"{subindent}... and {len(files) - 20} more files")
                file_count += len(files) - 20
        
        print(f"\nTotal files found: {file_count}")
    
    def explore_mimic_iii(self):
        """Explore MIMIC-III Demo dataset"""
        print(f"\n{'=' * 80}")
        print("MIMIC-III Demo Dataset Analysis")
        print(f"{'=' * 80}")
        
        if not os.path.exists(self.mimic_path):
            print(f"⚠ MIMIC-III path does not exist: {self.mimic_path}")
            return None
        
        # List all CSV files
        csv_files = list(Path(self.mimic_path).rglob("*.csv"))
        print(f"\nFound {len(csv_files)} CSV files:")
        for f in csv_files:
            print(f"  - {f.name}")
        
        # Load key tables
        tables = {}
        
        try:
            # NOTEEVENTS - Clinical notes
            noteevents_path = next(Path(self.mimic_path).rglob("NOTEEVENTS.csv"), None)
            if noteevents_path:
                print(f"\nLoading NOTEEVENTS...")
                tables['noteevents'] = pd.read_csv(noteevents_path)
                print(f"✓ Loaded {len(tables['noteevents'])} notes")
            
            # DIAGNOSES_ICD - Diagnosis codes
            diagnoses_path = next(Path(self.mimic_path).rglob("DIAGNOSES_ICD.csv"), None)
            if diagnoses_path:
                print(f"Loading DIAGNOSES_ICD...")
                tables['diagnoses'] = pd.read_csv(diagnoses_path)
                print(f"✓ Loaded {len(tables['diagnoses'])} diagnoses")
            
            # ADMISSIONS - Admission information
            admissions_path = next(Path(self.mimic_path).rglob("ADMISSIONS.csv"), None)
            if admissions_path:
                print(f"Loading ADMISSIONS...")
                tables['admissions'] = pd.read_csv(admissions_path)
                print(f"✓ Loaded {len(tables['admissions'])} admissions")
            
            # PATIENTS - Patient demographics
            patients_path = next(Path(self.mimic_path).rglob("PATIENTS.csv"), None)
            if patients_path:
                print(f"Loading PATIENTS...")
                tables['patients'] = pd.read_csv(patients_path)
                print(f"✓ Loaded {len(tables['patients'])} patients")
            
        except Exception as e:
            print(f"⚠ Error loading MIMIC-III tables: {e}")
            return None
        
        # Analyze NOTEEVENTS
        if 'noteevents' in tables:
            self._analyze_noteevents(tables['noteevents'])
        
        # Analyze DIAGNOSES
        if 'diagnoses' in tables:
            self._analyze_diagnoses(tables['diagnoses'])
        
        return tables
    
    def _analyze_noteevents(self, df):
        """Analyze NOTEEVENTS table"""
        print(f"\n{'=' * 80}")
        print("NOTEEVENTS Analysis")
        print(f"{'=' * 80}")
        
        print(f"\nShape: {df.shape}")
        print(f"\nColumns: {list(df.columns)}")
        
        print(f"\nMissing values:")
        print(df.isnull().sum())
        
        if 'CATEGORY' in df.columns:
            print(f"\nNote categories:")
            print(df['CATEGORY'].value_counts())
            
            # Plot category distribution
            plt.figure(figsize=(12, 6))
            df['CATEGORY'].value_counts().plot(kind='bar')
            plt.title('Distribution of Note Categories')
            plt.xlabel('Category')
            plt.ylabel('Count')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig('/kaggle/working/note_categories.png', dpi=300)
            print("✓ Saved plot: note_categories.png")
        
        if 'TEXT' in df.columns:
            # Analyze text lengths
            df['text_length'] = df['TEXT'].fillna('').str.len()
            print(f"\nText length statistics:")
            print(df['text_length'].describe())
            
            # Plot text length distribution
            plt.figure(figsize=(12, 6))
            plt.hist(df['text_length'], bins=50, edgecolor='black')
            plt.title('Distribution of Note Text Lengths')
            plt.xlabel('Text Length (characters)')
            plt.ylabel('Frequency')
            plt.tight_layout()
            plt.savefig('/kaggle/working/text_length_dist.png', dpi=300)
            print("✓ Saved plot: text_length_dist.png")
            
            # Show sample note
            print(f"\nSample clinical note:")
            print("-" * 80)
            sample_text = df[df['TEXT'].notna()]['TEXT'].iloc[0]
            print(sample_text[:500] + "..." if len(sample_text) > 500 else sample_text)
            print("-" * 80)
    
    def _analyze_diagnoses(self, df):
        """Analyze DIAGNOSES table"""
        print(f"\n{'=' * 80}")
        print("DIAGNOSES Analysis")
        print(f"{'=' * 80}")
        
        print(f"\nShape: {df.shape}")
        print(f"\nColumns: {list(df.columns)}")
        
        if 'ICD9_CODE' in df.columns:
            print(f"\nTop 10 most common ICD9 codes:")
            print(df['ICD9_CODE'].value_counts().head(10))
    
    def explore_pmc_patients(self):
        """Explore PMC-Patients dataset"""
        print(f"\n{'=' * 80}")
        print("PMC-Patients Dataset Analysis")
        print(f"{'=' * 80}")
        
        if not os.path.exists(self.pmc_path):
            print(f"⚠ PMC-Patients path does not exist: {self.pmc_path}")
            return None
        
        # List all files
        all_files = list(Path(self.pmc_path).rglob("*"))
        print(f"\nFound {len(all_files)} files/directories")
        
        # Look for common file types
        json_files = list(Path(self.pmc_path).rglob("*.json"))
        csv_files = list(Path(self.pmc_path).rglob("*.csv"))
        txt_files = list(Path(self.pmc_path).rglob("*.txt"))
        
        print(f"  - JSON files: {len(json_files)}")
        print(f"  - CSV files: {len(csv_files)}")
        print(f"  - TXT files: {len(txt_files)}")
        
        # Try to load data
        data = None
        
        if json_files:
            print(f"\nAttempting to load JSON file: {json_files[0].name}")
            try:
                data = pd.read_json(json_files[0], lines=True)
                print(f"✓ Loaded {len(data)} records")
                print(f"\nColumns: {list(data.columns)}")
                print(f"\nFirst record:")
                print(data.iloc[0])
            except Exception as e:
                print(f"⚠ Error loading JSON: {e}")
        
        elif csv_files:
            print(f"\nAttempting to load CSV file: {csv_files[0].name}")
            try:
                data = pd.read_csv(csv_files[0])
                print(f"✓ Loaded {len(data)} records")
                print(f"\nColumns: {list(data.columns)}")
                print(f"\nFirst few rows:")
                print(data.head())
            except Exception as e:
                print(f"⚠ Error loading CSV: {e}")
        
        return data
    
    def explore_i2b2(self):
        """Explore i2b2 dataset"""
        print(f"\n{'=' * 80}")
        print("i2b2 Dataset Analysis")
        print(f"{'=' * 80}")
        
        if not os.path.exists(self.i2b2_path):
            print(f"⚠ i2b2 path does not exist: {self.i2b2_path}")
            return None
        
        # List all files
        all_files = list(Path(self.i2b2_path).rglob("*"))
        print(f"\nFound {len(all_files)} files/directories")
        
        # Look for common file types
        xml_files = list(Path(self.i2b2_path).rglob("*.xml"))
        txt_files = list(Path(self.i2b2_path).rglob("*.txt"))
        ann_files = list(Path(self.i2b2_path).rglob("*.ann"))
        
        print(f"  - XML files: {len(xml_files)}")
        print(f"  - TXT files: {len(txt_files)}")
        print(f"  - ANN files: {len(ann_files)}")
        
        # Show sample files
        if txt_files:
            print(f"\nSample TXT file: {txt_files[0].name}")
            try:
                with open(txt_files[0], 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    print(content[:500] + "..." if len(content) > 500 else content)
            except Exception as e:
                print(f"⚠ Error reading file: {e}")
        
        return None
    
    def generate_summary_report(self, mimic_tables, pmc_data, i2b2_data):
        """Generate summary report of all datasets"""
        print(f"\n{'=' * 80}")
        print("DATASET SUMMARY REPORT")
        print(f"{'=' * 80}")
        
        report = []
        
        # MIMIC-III summary
        if mimic_tables:
            report.append("\n## MIMIC-III Demo Dataset")
            report.append(f"- Clinical Notes: {len(mimic_tables.get('noteevents', []))} records")
            report.append(f"- Diagnoses: {len(mimic_tables.get('diagnoses', []))} records")
            report.append(f"- Admissions: {len(mimic_tables.get('admissions', []))} records")
            report.append(f"- Patients: {len(mimic_tables.get('patients', []))} records")
        
        # PMC-Patients summary
        if pmc_data is not None:
            report.append("\n## PMC-Patients Dataset")
            report.append(f"- Total Records: {len(pmc_data)}")
            report.append(f"- Columns: {', '.join(pmc_data.columns)}")
        
        # i2b2 summary
        report.append("\n## i2b2 Dataset")
        report.append("- Structure: Annotated clinical text files")
        
        # Print report
        for line in report:
            print(line)
        
        # Save report
        with open('/kaggle/working/dataset_summary.txt', 'w') as f:
            f.write('\n'.join(report))
        
        print("\n✓ Summary report saved to: dataset_summary.txt")


def main():
    """Main exploration function"""
    
    print("=" * 80)
    print("Medical LLM Fine-tuning - Data Exploration")
    print("=" * 80)
    
    explorer = DatasetExplorer()
    
    # Explore directory structures
    explorer.explore_directory_structure(explorer.mimic_path, "MIMIC-III Demo")
    explorer.explore_directory_structure(explorer.pmc_path, "PMC-Patients")
    explorer.explore_directory_structure(explorer.i2b2_path, "i2b2 Dataset")
    
    # Explore datasets in detail
    mimic_tables = explorer.explore_mimic_iii()
    pmc_data = explorer.explore_pmc_patients()
    i2b2_data = explorer.explore_i2b2()
    
    # Generate summary report
    explorer.generate_summary_report(mimic_tables, pmc_data, i2b2_data)
    
    print("\n" + "=" * 80)
    print("Data Exploration Complete!")
    print("=" * 80)
    
    return mimic_tables, pmc_data, i2b2_data


if __name__ == "__main__":
    mimic_tables, pmc_data, i2b2_data = main()
