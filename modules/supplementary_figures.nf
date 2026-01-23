process GENERATE_FIGURE_SN1 {
    publishDir "${params.outdir}/supplementary_figures", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "fig_sn1_pairwise_scatter.png"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    python3 <<'PYEOF'
import sys
sys.path.insert(0, '$projectDir')
from Paper.functions_enhanced import FeaturesExtractor, PreProcessor, Plots
import pandas as pd
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix

# Load features
df = pd.read_csv('$csv')

# Drop specific columns as in notebook
df.drop(columns=['five_prime_seq','three_prime_seq',
                 'dg_1_4','dg_5_8','dg_13_14','dg_18_19',
                 'pos1_U','pos19_A'], inplace=True, errors='ignore')

# Use label encoder (not one-hot) as in original notebook
processor = PreProcessor()
dfle = processor.encoder(df, 'label')

# Get correlation with Label and select top features
corr_matrix = dfle.corr()
sorted_features = corr_matrix["Label"].abs().sort_values(ascending=False).index

# Select top 6 features (excluding Label itself)
n = 6
top_features = sorted_features.to_list()[1:n]

# Create pairwise scatter matrix
fig = plt.figure(figsize=(12, 8))
scatter_matrix(dfle[top_features], figsize=(12, 8), alpha=0.6, diagonal='hist')

plt.suptitle('Fig. SN.1: Pairwise Scatterplots and Marginal Distributions\\nTop Thermodynamic and Compositional Features', 
             fontsize=14, y=1.0)
plt.tight_layout()
plt.savefig('fig_sn1_pairwise_scatter.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"Generated Fig. SN.1 with features: {', '.join(top_features)}")
PYEOF
    """
}

process GENERATE_FIGURE_SN2 {
    publishDir "${params.outdir}/supplementary_figures", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "fig_sn2_permutation_importance.png"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    generate_fig_sn2.py $csv fig_sn2_permutation_importance.png $projectDir
    """
}

process GENERATE_FIGURE_SN3 {
    publishDir "${params.outdir}/supplementary_figures", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "fig_sn3_permutation_importance.png"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    generate_fig_sn3.py $csv fig_sn3_permutation_importance.png $projectDir
    """
}
