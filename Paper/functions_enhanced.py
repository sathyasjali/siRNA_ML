
from Bio.Seq import Seq
from Bio import SeqIO
from Bio.SeqUtils import gc_fraction as GC
from seqfold import dg, Struct
from Bio.SeqUtils import MeltingTemp as mt
import pandas as pd
from pandas.plotting import scatter_matrix

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.preprocessing import LabelEncoder


import math
from collections import Counter
from Bio.Seq import Seq
from Bio import SeqIO
from Bio.SeqUtils import gc_fraction as GC, MeltingTemp as mt
from seqfold import dg
import RNA
import pandas as pd


class FeaturesExtractor:

    def __init__(self, fasta_file):
        self.fasta_file = fasta_file
        self.stacking_table = {
            'AA': -1.00, 'AC': -1.44, 'AG': -1.28, 'AU': -0.88,
            'CA': -1.45, 'CC': -1.84, 'CG': -2.17, 'CU': -1.45,
            'GA': -1.30, 'GC': -2.24, 'GG': -1.84, 'GU': -1.44,
            'UA': -0.88, 'UC': -1.45, 'UG': -1.30, 'UU': -1.00
        }
        self.toxic_motifs = ['UCU', 'UCCG', 'GUGG']
        self.efficacy_motifs = ['AAU', 'AUU', 'UUA', 'AUA']

    def generate_feature_categories(self, df):
        """Automatically assigns feature columns to one of four predefined categories:
        Composition, Motifs and Regulatory Elements, Thermodynamic Stability, Structural Complexity.
        Returns a dictionary of categorized features.
        """
        all_features = set(df.columns.to_list())

        motif_features = {
            'five_prime_AU', 'five_prime_GC',
            'Palindrome_7mer',
            'Motif_UCU', 'Motif_UCCG', 'Motif_GUGG',
            'Motif_AAU', 'Motif_AUU', 'Motif_UUA', 'Motif_AUA'
        }

        thermo_features = {
            'Global_ΔG', 'Global_Tm', 'duplex_dG', 'stacking_energy'
        }

        structure_features = {
            'RNAfold_MFE', 'RNAfold_bp', 'RNAfold_loops',
            'MFE_per_nt', 'Shannon_entropy'
        }

        label_feature = {'Label'}

        non_composition = motif_features | thermo_features | structure_features | label_feature
        composition_features = sorted(all_features - non_composition)

        feature_categories = {
            "C": sorted(composition_features), #Composition
            "M": sorted(motif_features), #Motifs and Regulatory Elements
            "T": sorted(thermo_features), #Thermodynamic Stability
            "S": sorted(structure_features) #Structural Complexity
        }

        return feature_categories


    def shannon_entropy(self, seq):
        freq = Counter(seq)
        probs = [v / len(seq) for v in freq.values()]
        return round(-sum(p * math.log2(p) for p in probs if p > 0), 4)

    def is_palindrome(self, s):
        return s == str(Seq(s).reverse_complement())

    def get_dinucleotides(self):
        return ["AA", "AC", "AG", "AU", "CA", "CC", "CG", "CU", "GA", "GC", "GG", "GU", "UA", "UC", "UG", "UU"]


    def get_trinucleotides(self): 
        return ["AAA", "AAC", "AAU", "AAG", "ACA", "ACC", "ACU", "ACG", "AUA", "AUC", "AUU", "AUG", 
                  "AGA", "AGC", "AGU", "AGG", "GGA", "GGC", "GGU", "GGG", "GCA", "GCC", "GCU", "GCG", 
                  "GUA", "GUC", "GUU", "GUG", "GAG", "GAA", "GAC", "GAU", "GUG", "CAA", "CAC", "CAU", 
                  "CAG", "CCA", "CCC", "CCU", "CCG", "CGA", "CGC", "CGU", "CGG", "CUA", "CUC", "CUU", 
                  "CUG", "UAA", "UAC", "UAU", "UAG", "UCA", "UCC", "UCU", "UCG", "UGA", "UGC", "UGU", 
                  "UGG", "UUA", "UUC", "UUU", "UUG"]

    def calculate_dinucleotide_freqs(self, sequence, dinucleotides): 
        dinucleotides_freqs = []

        counts = {d: 0 for d in dinucleotides}

        for i in range(len(sequence) - 1):
            dinuc = sequence[i:i+2]
            if dinuc in counts:
                counts[dinuc] += 1

        for dinuc in dinucleotides:
            frequency = round((counts[dinuc] / (len(sequence) - 1)) * 100, 3)
            dinucleotides_freqs.append(frequency)

        return dinucleotides_freqs

    def calculate_trinucleotide_freqs(self, sequence, trinucleotides): 
        trinucleotides_freqs = []

        counts = {d: 0 for d in trinucleotides}

        for i in range(len(sequence) - 2):
            trinuc = sequence[i:i+3]
            if trinuc in counts:
                counts[trinuc] += 1

        for trinuc in trinucleotides:
            frequency = round((counts[trinuc] / (len(sequence) - 2)) * 100, 3)
            trinucleotides_freqs.append(frequency)

        return trinucleotides_freqs


    def extract(self, threshold=None):
        sequences = [s for s in SeqIO.parse(self.fasta_file, "fasta")]
        print(len(sequences))
        scores = []
        for seq in sequences:
            score = float(seq.id[5:])
            if threshold is not None:
                scores.append(1.0 if score >= threshold else 0.0)
            else:
                scores.append(score)

        position_nts = [[] for _ in range(21)]
        data = {
            'GC_Content': [], 'Global_ΔG': [], 'Global_Tm': [],
            'five_prime_AU': [], 'five_prime_GC': [],
            'five_prime_seq': [], 'three_prime_seq': [], 'Label': scores,
            'duplex_dG': [], 'stacking_energy': [],
            'pos1_U': [], 'pos19_A': [], 'pos13_not_G': [], 'GC_skew_5p_vs_3p': [],
            'RNAfold_MFE': [], 'RNAfold_bp': [], 'RNAfold_loops': [], 'MFE_per_nt': [],
            'dg_1_4': [], 'dg_5_8': [], 'dg_13_14': [], 'dg_18_19': [],
            'AU_GC_ratio': [], 'AU_GC_5p': [], 'AU_GC_3p': [],
            'Shannon_entropy': [], 'Palindrome_7mer': []
        }

        dinucleotides = self.get_dinucleotides()
        trinucleotides = self.get_trinucleotides()

        dinucleotides_freqs = []  # one row per sequence
        trinucleotides_freqs = []  # one row per sequence

        # Add motif flags
        for motif in self.toxic_motifs + self.efficacy_motifs:
            data[f'Motif_{motif}'] = []

        for seq in sequences:
            s = str(seq.seq).upper().replace("T", "U")
            five = s[:7]
            three = s[-7:]

            dinucleotides_freqs.append(self.calculate_dinucleotide_freqs(s, dinucleotides))
            trinucleotides_freqs.append(self.calculate_trinucleotide_freqs(s, trinucleotides))

            # Base positions
            for i in range(21):
                position_nts[i].append(s[i] if i < len(s) else 'N')

            # Global properties
            data['GC_Content'].append(round(GC(s), 3))
            data['Global_ΔG'].append(dg(s, temp=25.0))
            data['Global_Tm'].append(round(mt.Tm_NN(s, nn_table=mt.RNA_NN3), 2))

            # 5' and 3' subsequences
            gc5 = round(GC(five), 3)
            data['five_prime_GC'].append(gc5)
            data['five_prime_AU'].append(round(1 - gc5, 3))
            data['five_prime_seq'].append(five)
            data['three_prime_seq'].append(three)

            # Duplex ∆G
            antisense = s
            sense = str(Seq(antisense).reverse_complement()).replace("T", "U")
            data['duplex_dG'].append(RNA.duplexfold(antisense, sense).energy)

            # Stacking energy
            se = sum(self.stacking_table.get(s[i:i+2], 0.0) for i in range(len(s) - 1))
            data['stacking_energy'].append(round(se, 3))

            # Position-based design flags
            data['pos1_U'].append(int(s[0] == 'U'))
            data['pos19_A'].append(int(len(s) > 18 and s[18] == 'A'))
            data['pos13_not_G'].append(int(len(s) > 12 and s[12] != 'G'))
            data['GC_skew_5p_vs_3p'].append(round(GC(five) - GC(three), 3))

            # RNAfold
            structure, mfe = RNA.fold(s)
            data['RNAfold_MFE'].append(round(mfe, 2))
            data['RNAfold_bp'].append(structure.count('(') + structure.count(')'))
            data['RNAfold_loops'].append(structure.count('.') - structure.count('(') - structure.count(')'))
            data['MFE_per_nt'].append(round(mfe / len(s), 4))

            # Windowed ∆G
            data['dg_1_4'].append(dg(s[0:4]))
            data['dg_5_8'].append(dg(s[4:8]))
            data['dg_13_14'].append(dg(s[12:14]))
            data['dg_18_19'].append(dg(s[17:19]))

            # A/U vs G/C ratios
            a, u, g, c = s.count('A'), s.count('U'), s.count('G'), s.count('C')
            data['AU_GC_ratio'].append(round((a + u + 0.01) / (g + c + 0.01), 3))
            data['AU_GC_5p'].append(round((five.count('A') + five.count('U') + 0.01) / (five.count('G') + five.count('C') + 0.01), 3))
            data['AU_GC_3p'].append(round((three.count('A') + three.count('U') + 0.01) / (three.count('G') + three.count('C') + 0.01), 3))

            # Entropy
            data['Shannon_entropy'].append(self.shannon_entropy(s))

            # Motif flags
            for motif in self.toxic_motifs + self.efficacy_motifs:
                data[f'Motif_{motif}'].append(int(motif in s))

            # Palindromes
            data['Palindrome_7mer'].append(int(any(self.is_palindrome(s[i:i+7]) for i in range(len(s) - 6))))

        # Add dinucleotide frequency columns
        for i, dinuc in enumerate(dinucleotides):
            data[dinuc + '%'] = [row[i] for row in dinucleotides_freqs]

        # Add trinucleotide frequency columns
        for i, trinuc in enumerate(trinucleotides):
            data[trinuc + '%'] = [row[i] for row in trinucleotides_freqs]

        # Add position-specific columns
        for i, col in enumerate(position_nts):
            data[f'P{i+1}'] = col

        return pd.DataFrame(data)
    
class PreProcessor:

    def __init__(self):
       return None

    def preprocess(self, df):
        df = df.replace([np.inf, -np.inf], np.nan)

        df.dropna(inplace=True)

        df.drop(
            df.index[
                (df['Global_ΔG'] > 100.0) | (df['Global_ΔG'] < -100.0)
            ],
            inplace=True
        )

        df.reset_index(drop=True, inplace=True)

        return df

    def encoder(self, df, method='label', primes=False):
        df_copy = df.copy()
        
        # Get only base position columns P1 to P21
        position_cols = [f'P{i+1}' for i in range(21)]

        if primes == True:
            position_cols = position_cols + ['three_prime_seq']

        if method == 'label':
            le = LabelEncoder()
            # Encode all string/object/categorical columns
            for col in df_copy.columns:
                # Check if column is non-numeric (handles 'object', 'string', and 'str' dtypes)
                if df_copy[col].dtype == 'object' or df_copy[col].dtype.name in ['string', 'str']:
                    df_copy[col] = le.fit_transform(df_copy[col])

        elif method == 'onehot':
            # Only one-hot encode the position columns
            cols_to_encode = [col for col in position_cols if col in df_copy.columns]
            df_copy = pd.get_dummies(df_copy, columns=cols_to_encode, drop_first=False)

        else:
            raise ValueError("Encoding method must be either 'label' or 'onehot'.")

        return df_copy
    
class Plots: 
    
    def __init__(self, df):
        self.df = df

    def plot_hist_dist(self):

        cols = 8
        rows = 14

        # Create subplots
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
        axes = axes.flatten()  # flatten in case of 2D axes array

        for i, col in enumerate(self.df.columns):
            ax = axes[i]
            self.df[col].hist(bins=50, ax=ax)
            ax.set_title(col)
            ax.tick_params(axis='x', labelrotation=45)

        # Hide unused subplots if any
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        fig.tight_layout()
        plt.show()

    def plot_most_corr(self, n=6, show=False): 

        corr_matrix = self.df.corr()
        sorted_features = corr_matrix["Label"].abs().sort_values(ascending=False).index

        # Use the returned figure to avoid losing the plot when show() is called elsewhere
        fig = scatter_matrix(self.df[sorted_features.to_list()[1:n]], figsize=(12, 8))

        plt.tight_layout()
        if show:
            plt.show()

        return fig
