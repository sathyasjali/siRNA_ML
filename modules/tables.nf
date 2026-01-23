process GENERATE_TABLE_1 {
    publishDir "${params.outdir}/tables", mode: 'copy'
    
    input:
    path 'supplementary_tables/*'
    
    output:
    path "table_1_results_summary.csv"
    path "table_1_results_summary.tex"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    generate_table_1.py
    """
}