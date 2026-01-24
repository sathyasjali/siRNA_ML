# Setup Instructions for siRNA_ML Pipeline

## Prerequisites
- Conda/Miniconda installed
- Git installed  
- At least 4GB free disk space

## Environment Setup

### Create Conda Environment
```bash
conda create -n sirna_analysis python=3.11 -y
conda activate sirna_analysis
conda install -y numpy pandas scipy matplotlib seaborn scikit-learn
pip install biopython joblib
```

## Running the Pipeline

```bash
git clone https://github.com/sathyasjali/siRNA_ML.git
cd siRNA_ML
conda activate sirna_analysis
nextflow run main.nf
```

## Pushing Results

```bash
# Remove results/ from .gitignore
sed -i '' '/^results\/$/d' .gitignore

# Add and push
git add results/ .gitignore
git commit -m "Add pipeline results"
git push origin main
```
