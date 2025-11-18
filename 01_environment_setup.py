"""
Medical LLM Fine-tuning - Step 1: Environment Setup
Run this first in your Kaggle notebook to set up the environment
"""

import subprocess
import sys

def install_dependencies():
    """Install all required packages"""
    
    print("=" * 80)
    print("Installing Dependencies...")
    print("=" * 80)
    
    packages = [
        "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118",
        "transformers==4.36.0",
        "datasets==2.16.0",
        "peft==0.7.1",
        "bitsandbytes==0.41.3",
        "accelerate==0.25.0",
        "trl==0.7.4",
        "evaluate==0.4.1",
        "rouge-score==0.1.2",
        "bert-score==0.3.13",
        "scikit-learn==1.3.2",
        "pandas==2.1.4",
        "numpy==1.24.3",
        "spacy==3.7.2",
        "nltk==3.8.1",
        "wandb==0.16.1",
        "matplotlib",
        "seaborn",
    ]
    
    for package in packages:
        print(f"\nInstalling {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + package.split())
    
    print("\n" + "=" * 80)
    print("Downloading spaCy model...")
    print("=" * 80)
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    
    print("\n" + "=" * 80)
    print("Downloading NLTK data...")
    print("=" * 80)
    import nltk
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    
    print("\n✓ All dependencies installed successfully!")


def verify_environment():
    """Verify that the environment is set up correctly"""
    
    print("\n" + "=" * 80)
    print("Verifying Environment...")
    print("=" * 80)
    
    import torch
    import transformers
    import datasets
    import peft
    
    print(f"\n✓ Python version: {sys.version}")
    print(f"✓ PyTorch version: {torch.__version__}")
    print(f"✓ Transformers version: {transformers.__version__}")
    print(f"✓ Datasets version: {datasets.__version__}")
    print(f"✓ PEFT version: {peft.__version__}")
    
    print(f"\n✓ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"✓ CUDA version: {torch.version.cuda}")
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠ WARNING: CUDA not available. Please enable GPU in Kaggle settings.")
    
    print("\n✓ Environment verification complete!")


def check_dataset_paths():
    """Check if dataset paths exist"""
    
    print("\n" + "=" * 80)
    print("Checking Dataset Paths...")
    print("=" * 80)
    
    import os
    
    dataset_paths = {
        'MIMIC-III Demo': '/kaggle/input/mimic-iii-demo',
        'PMC-Patients': '/kaggle/input/pmc-patients',
        'i2b2 Dataset': '/kaggle/input/i2b2dataset',
    }
    
    all_exist = True
    for name, path in dataset_paths.items():
        exists = os.path.exists(path)
        status = "✓" if exists else "✗"
        print(f"{status} {name}: {path}")
        if not exists:
            all_exist = False
            print(f"  ⚠ WARNING: Path does not exist. Please add this dataset to your Kaggle notebook.")
    
    if all_exist:
        print("\n✓ All dataset paths verified!")
    else:
        print("\n⚠ Some datasets are missing. Please add them to your Kaggle notebook.")
    
    return all_exist


def main():
    """Main setup function"""
    
    print("=" * 80)
    print("Medical LLM Fine-tuning - Environment Setup")
    print("=" * 80)
    
    # Install dependencies
    install_dependencies()
    
    # Verify environment
    verify_environment()
    
    # Check dataset paths
    check_dataset_paths()
    
    print("\n" + "=" * 80)
    print("Setup Complete! You can now proceed to data exploration.")
    print("=" * 80)


if __name__ == "__main__":
    main()
