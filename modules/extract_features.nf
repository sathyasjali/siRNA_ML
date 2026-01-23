process EXTRACT_FEATURES {
    publishDir "${params.outdir}", mode: 'copy'
    
    input:
    path fasta
    
    output:
    path "features.csv"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    python3 <<'PYEOF'
import sys
sys.path.insert(0, '${projectDir}')
from Paper.functions_enhanced import FeaturesExtractor, PreProcessor

extractor = FeaturesExtractor('${fasta}')
df = extractor.extract(threshold=None)
df.drop(columns=['five_prime_seq','three_prime_seq','dg_1_4','dg_5_8','dg_13_14','dg_18_19','pos1_U','pos19_A'], inplace=True, errors='ignore')

preprocessor = PreProcessor()
df = preprocessor.preprocess(df)
df.to_csv('features.csv', index=False)
print(f'Extracted {len(df)} sequences, {len(df.columns)-1} features')
PYEOF
    """
}
