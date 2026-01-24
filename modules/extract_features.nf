process EXTRACT_FEATURES {
    publishDir "${params.outdir}/features", mode: 'copy', pattern: "features.csv"
    publishDir "${params.outdir}/data", mode: 'copy', pattern: "*.{csv,txt,fasta}"
    
    input:
    path fasta, stageAs: 'input_sequences.fasta'
    
    output:
    path "features.csv", emit: features
    path "input.fasta"
    path "huesken_dataset.csv"
    path "train_dataset.csv"
    path "test_dataset.csv"
    path "train_indices.txt"
    path "test_indices.txt"
    path "train_test_split_summary.txt"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    
    # Copy original FASTA file
    cp $fasta input.fasta
    
    python3 <<'PYEOF'

import sys
sys.path.insert(0, '${projectDir}')
from Paper.functions_enhanced import FeaturesExtractor, PreProcessor
import pandas as pd
from sklearn.model_selection import train_test_split

print('=' * 60)
print('EXTRACTING FEATURES AND CREATING TRAIN/TEST SPLITS')
print('=' * 60)

# Extract features using the staged file
print('\\nExtracting features from FASTA...')
extractor = FeaturesExtractor('input_sequences.fasta')
df = extractor.extract(threshold=None)

# Save original extracted dataset (before dropping columns)
df.to_csv('huesken_dataset.csv', index=False)
print(f'Saved original dataset: {len(df)} sequences, {len(df.columns)} columns')

# Drop columns
df.drop(columns=['five_prime_seq','three_prime_seq','dg_1_4','dg_5_8',
                 'dg_13_14','dg_18_19','pos1_U','pos19_A'], 
        inplace=True, errors='ignore')

# Preprocess
preprocessor = PreProcessor()
df = preprocessor.preprocess(df)

# Save processed features
df.to_csv('features.csv', index=False)
print(f'Saved processed features: {len(df)} sequences, {len(df.columns)-1} features')

# Create train/test split
X = df.drop(columns=['Label'])
y = df['Label']

train_indices, test_indices = train_test_split(
    range(len(df)), 
    test_size=${params.test_size}, 
    random_state=${params.random_seed}
)

print(f'\\nCreated new split with test_size=${params.test_size}, random_seed=${params.random_seed}')

# Save split datasets
train_df = df.iloc[train_indices]
test_df = df.iloc[test_indices]

train_df.to_csv('train_dataset.csv', index=False)
test_df.to_csv('test_dataset.csv', index=False)

# Save indices
with open('train_indices.txt', 'w') as f:
    f.write('\\n'.join(map(str, sorted(train_indices))))

with open('test_indices.txt', 'w') as f:
    f.write('\\n'.join(map(str, sorted(test_indices))))

# Save summary
with open('train_test_split_summary.txt', 'w') as f:
    f.write(f'Train/Test Split Summary\\n')
    f.write(f'========================\\n')
    f.write(f'Split method: Newly created\\n')
    f.write(f'Test size: ${params.test_size}\\n')
    f.write(f'Random seed: ${params.random_seed}\\n')
    f.write(f'\\nDataset:\\n')
    f.write(f'  Total samples: {len(df)}\\n')
    f.write(f'  Training samples: {len(train_indices)} ({len(train_indices)/len(df)*100:.1f}%)\\n')
    f.write(f'  Test samples: {len(test_indices)} ({len(test_indices)/len(df)*100:.1f}%)\\n')
    f.write(f'\\nTraining set statistics:\\n')
    f.write(f'  Label mean: {train_df["Label"].mean():.4f}\\n')
    f.write(f'  Label std: {train_df["Label"].std():.4f}\\n')
    f.write(f'  Label range: [{train_df["Label"].min():.4f}, {train_df["Label"].max():.4f}]\\n')
    f.write(f'\\nTest set statistics:\\n')
    f.write(f'  Label mean: {test_df["Label"].mean():.4f}\\n')
    f.write(f'  Label std: {test_df["Label"].std():.4f}\\n')
    f.write(f'  Label range: [{test_df["Label"].min():.4f}, {test_df["Label"].max():.4f}]\\n')

print('\\nSaved train/test split:')
print(f'  train_dataset.csv: {len(train_df)} samples')
print(f'  test_dataset.csv: {len(test_df)} samples')
print(f'  train_indices.txt: {len(train_indices)} indices')
print(f'  test_indices.txt: {len(test_indices)} indices')
print(f'  train_test_split_summary.txt')
print('\\n' + '=' * 60)
PYEOF
    """
}