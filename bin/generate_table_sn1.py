#!/usr/bin/env python3
import sys
import pandas as pd

def create_feature_table():
    """Create Table SN.1: Summary of features used for siRNA efficacy modeling"""
    
    data = {
        'Feature Category': [
            'Sequence Composition',
            'Sequence Composition',
            'Sequence Composition',
            'Sequence Composition',
            'Sequence Composition',
            'Sequence Composition',
            'Sequence Composition',
            'Sequence Composition',
            'Sequence Composition',
            'Sequence Composition',
            'Sequence Composition',
            'Regulatory and Structural Motifs',
            'Regulatory and Structural Motifs',
            'Regulatory and Structural Motifs',
            'Thermodynamic Features',
            'Thermodynamic Features',
            'Thermodynamic Features',
            'Thermodynamic Features',
            'Structural Complexity',
            'Structural Complexity',
            'Structural Complexity',
            'Structural Complexity'
        ],
        'Feature Description': [
            'P1–P21 (position-specific nucleotides)',
            'Mononucleotide frequencies (e.g., A%, C%, G%, U%)',
            'Dinucleotide frequencies (e.g., GC%, AU%, etc.)',
            'Trinucleotide frequencies (e.g., AAG%, GCU%, etc.)',
            'GC content',
            'GC skew between 5′ and 3′ ends',
            'Global AU/GC ratio',
            'AU/GC ratio at 5′ end',
            'AU/GC ratio at 3′ end',
            'Shannon entropy',
            'G excluded at position 13',
            'Palindromic sequence motif',
            'Known enhancer motifs (e.g., UCU, UCCG, AAU, AUU, UUA, AUA)',
            'Known inhibitory or toxic motif (e.g., GUGG)',
            'Global folding free energy (ΔG)',
            'Melting temperature (Tm)',
            'Duplex binding free energy',
            'Stacking energy (nearest-neighbor model)',
            'Minimum free energy from RNAfold',
            'Number of base pairs',
            'Number of structural loops',
            'Energy per nucleotide'
        ]
    }
    
    df = pd.DataFrame(data)
    return df

def save_as_csv(df, output_path):
    """Save table as CSV"""
    df.to_csv(output_path, index=False)
    print(f"Saved CSV: {output_path}")

def save_as_latex(df, output_path):
    """Save table as LaTeX format"""
    latex_str = df.to_latex(index=False, 
                           escape=False,
                           column_format='p{4cm}p{10cm}',
                           caption='Summary of features used for siRNA efficacy modeling, grouped by category. Full details and abbreviations are provided in the Methods section.',
                           label='tab:sn1')
    
    with open(output_path, 'w') as f:
        f.write(latex_str)
    print(f"Saved LaTeX: {output_path}")

def main(outdir):
    """Generate Table SN.1 in multiple formats"""
    print("Generating Table SN.1...")
    
    df = create_feature_table()
    
    # Save as CSV
    csv_path = f"{outdir}/table_sn1_features.csv"
    save_as_csv(df, csv_path)
    
    # Save as LaTeX
    latex_path = f"{outdir}/table_sn1_features.tex"
    save_as_latex(df, latex_path)
    
    # Print summary
    print(f"\nTable SN.1 Summary:")
    print(f"  Total features: {len(df)}")
    print(f"  Categories: {df['Feature Category'].nunique()}")
    print(f"\nFeatures by category:")
    print(df.groupby('Feature Category').size())
    
    print(f"\nGenerated Table SN.1:")
    print(f"  - {csv_path}")
    print(f"  - {latex_path}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python generate_table_sn1.py <output_directory>")
        sys.exit(1)
    main(sys.argv[1])