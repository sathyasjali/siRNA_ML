#!/usr/bin/env nextflow
nextflow.enable.dsl = 2

params.data = "data/input_data.fasta"
params.outdir = "results"
params.test_size = 0.2
params.random_seed = 42

// Include modules
include { EXTRACT_FEATURES } from './modules/extract_features'
include { REGRESSION_ANALYSIS; REGRESSION_FEATURE_IMPORTANCE } from './modules/regression'
include { CLASSIFICATION_ANALYSIS; CLASSIFICATION_FEATURE_IMPORTANCE } from './modules/classification'
include { FEATURE_GROUP_ANALYSIS } from './modules/feature_group_analysis'
include { GENERATE_PRIMARY_FIGURES } from './modules/primary_figures'
include { GENERATE_FIGURE_SN1; GENERATE_FIGURE_SN2; GENERATE_FIGURE_SN3 } from './modules/supplementary_figures'
include { GENERATE_TABLE_SN1; GENERATE_TABLE_SN2; GENERATE_TABLE_SN3; GENERATE_TABLE_SN4; GENERATE_TABLE_SN5; GENERATE_TABLE_SN6; GENERATE_TABLE_SN7} from './modules/supplementary_tables'
include { GENERATE_TABLE_1} from './modules/tables'

workflow {
    ch_data = Channel.fromPath(params.data)
    
    // Extract features and get only the features.csv for downstream processes
    EXTRACT_FEATURES(ch_data)
    features_ch = EXTRACT_FEATURES.out.features
    
    // Regression analyses
    REGRESSION_ANALYSIS(features_ch)
    REGRESSION_FEATURE_IMPORTANCE(features_ch)
    
    // Classification analyses
    CLASSIFICATION_ANALYSIS(features_ch)
    CLASSIFICATION_FEATURE_IMPORTANCE(features_ch)
    
    // Generate paper figures and tables
    GENERATE_PRIMARY_FIGURES(features_ch)
    FEATURE_GROUP_ANALYSIS(features_ch)
    
    // Generate supplementary figures
    GENERATE_FIGURE_SN1(features_ch)
    GENERATE_FIGURE_SN2(features_ch)
    GENERATE_FIGURE_SN3(features_ch)

    // Generate supplementary tables
    GENERATE_TABLE_SN1()
    GENERATE_TABLE_SN2(features_ch)
    GENERATE_TABLE_SN3(features_ch)
    GENERATE_TABLE_SN4(features_ch)
    GENERATE_TABLE_SN5(features_ch)
    GENERATE_TABLE_SN6(features_ch)
    GENERATE_TABLE_SN7(features_ch)

    // Generate main Table 1 (after all supplementary tables are complete)
    all_tables = Channel.empty()
        .concat(GENERATE_TABLE_SN2.out)
        .concat(GENERATE_TABLE_SN3.out)
        .concat(GENERATE_TABLE_SN4.out)
        .concat(GENERATE_TABLE_SN5.out)
        .concat(GENERATE_TABLE_SN6.out)
        .concat(GENERATE_TABLE_SN7.out)
        .flatten()
        .collect()
    GENERATE_TABLE_1(all_tables)
}