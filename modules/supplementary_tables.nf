process GENERATE_TABLE_SN1 {
    publishDir "${params.outdir}/supplementary_tables", mode: 'copy'
    
    output:
    path "table_sn1_features.csv"
    path "table_sn1_features.tex"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    generate_table_sn1.py .
    """
}
process GENERATE_TABLE_SN2 {
    publishDir "${params.outdir}/supplementary_tables", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "table_sn2_regression_performance.csv"
    path "table_sn2_regression_performance.tex"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    generate_table_sn2.py $csv . $projectDir
    """
}
process GENERATE_TABLE_SN3 {
    publishDir "${params.outdir}/supplementary_tables", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "table_sn3_svr_performance.csv"
    path "table_sn3_svr_performance.tex"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    generate_table_sn3.py $csv . $projectDir
    """
}
process GENERATE_TABLE_SN4 {
    publishDir "${params.outdir}/supplementary_tables", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "table_sn4_xgboost_performance.csv"
    path "table_sn4_xgboost_performance.tex"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    generate_table_sn4.py $csv . $projectDir
    """
}
process GENERATE_TABLE_SN5 {
    publishDir "${params.outdir}/supplementary_tables", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "table_sn5_logistic_regression.csv"
    path "table_sn5_logistic_regression.tex"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    generate_table_sn5.py $csv . $projectDir
    """
}
process GENERATE_TABLE_SN6 {
    publishDir "${params.outdir}/supplementary_tables", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "table_sn6_svm.csv"
    path "table_sn6_svm.tex"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    generate_table_sn6.py $csv . $projectDir
    """
}
process GENERATE_TABLE_SN7 {
    publishDir "${params.outdir}/supplementary_tables", mode: 'copy'
    
    input:
    path csv
    
    output:
    path "table_sn7_random_forest.csv"
    path "table_sn7_random_forest.tex"
    
    script:
    """
    source \$(conda info --base)/etc/profile.d/conda.sh
    conda activate sirna_analysis
    generate_table_sn7.py $csv . $projectDir
    """
}