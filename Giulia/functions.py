
from Bio.Seq import Seq
from Bio import SeqIO
from Bio.SeqUtils import GC
from seqfold import dg, Struct
from Bio.SeqUtils import MeltingTemp as mt
import pandas as pd
from pandas.plotting import scatter_matrix
import RNA 

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.preprocessing import LabelEncoder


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

    def extraction(self, threshold=None): 
        scores = []
        try: 
    
            for seqs in SeqIO.parse(self.fasta_file, "fasta"):
                score = float(seqs.id[5:])
                if threshold is not None: 
                    if score >= threshold: 
                        scores.append(float(1))
                    else: 
                        scores.append(float(0))
                else: 
                    scores.append(score)
        except FileNotFoundError:
            print("Error: Fasta file not found.")
        except Exception as e: 
            print("An error occurred:", e)
        return scores 
    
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
    
    def compute_local_gc_windows(self, sequence, k=5):
        """
        Compute local GC content over sliding windows of size k.
        Returns list of GC content values (as percentages).
        """
        sequence = sequence.upper().replace('N', '')
        window_gc = []

        for i in range(len(sequence) - k + 1):
            window = sequence[i:i+k]
            gc = round(GC(window), 3) if len(window) == k else 0.0
            window_gc.append(gc)

        return window_gc

    def clean_and_create_vars(self, scores): 
        self.sequences = []
        gc_contents = []
        dgs = []
        Tms = []
        five_prime_AU = []
        five_prime_GC = []
        five_prime_7nt = []
        three_prime_7nt = []
        gc_contents_local = []

        position_nts = [[] for _ in range(21)]

        seqs_ids = []
        position_nucleotides = [[] for _ in range(21)]

        dinucleotides = self.get_dinucleotides()
        trinucleotides = self.get_trinucleotides()

        dinucleotides_freqs = []  # one row per sequence
        trinucleotides_freqs = []  # one row per sequence

        # data = {}

        for seq_record in SeqIO.parse(self.fasta_file, "fasta"):
            sequence = str(seq_record.seq).upper().replace("T", "U")
            self.sequences.append(sequence)

            # Clean for GC
            gc = round(GC(sequence), 3)
            gc_contents.append(gc)

            # ΔG
            delta_G = dg(sequence, temp=25.0)
            dgs.append(delta_G)

            # Tm
            Tm = mt.Tm_NN(sequence, check=True, strict=False, nn_table=mt.RNA_NN3)
            Tms.append(round(Tm, 2))

            # 5' A/U and G/C content (first 7 bases)
            five_prime_subseq = sequence[:7]
            five_gc = round(GC(five_prime_subseq), 3)
            five_au = round(1 - five_gc, 3)
            five_prime_AU.append(five_au)
            five_prime_GC.append(five_gc)

            # Sequence ID and Position-specific nucleotides
            seqs_ids.append(seq_record.id)
            for i in range(21):
                position_nucleotides[i].append(sequence[i])

            # Frequencies
            dinucleotides_freqs.append(self.calculate_dinucleotide_freqs(sequence, dinucleotides))
            trinucleotides_freqs.append(self.calculate_trinucleotide_freqs(sequence, trinucleotides))

            # 5' and 3' end (7 nt)
            five_prime_7nt.append(sequence[:7])
            three_prime_7nt.append(sequence[-7:])

            gc_k_windows = self.compute_local_gc_windows(sequence, k=5)
            for idx, val in enumerate(gc_k_windows):
                gc_contents_local.append(val)
                # data.setdefault(f'GC_{idx+1}', []).append(val)

        # Construct the data dictionary
        data = {
            **{f'P{i+1}': position_nucleotides[i] for i in range(21)},
            **{f'GC_{i+1}': [gc_contents_local[j] for j in range(i, len(gc_contents_local), 17)] for i in range(17)},
            'GC_Content': gc_contents,
            'Global_Tm': Tms,
            'Global_ΔG': dgs,
            '5prime_AU': five_prime_AU,
            '5prime_GC': five_prime_GC,
            '5prime_7nt': five_prime_7nt,
            '3prime_7nt': three_prime_7nt,
            'duplex_dGs': duplex_dGs,
            'Label': scores
        }

        #Add new features to dataset 
        for motif in self.toxic_motifs + self.efficacy_motifs:
            data[f'Motif_{motif}'] = []

        # Add dinucleotide frequency columns
        for i, dinuc in enumerate(dinucleotides):
            data[dinuc + '%'] = [row[i] for row in dinucleotides_freqs]

        # Add trinucleotide frequency columns
        for i, trinuc in enumerate(trinucleotides):
            data[trinuc + '%'] = [row[i] for row in trinucleotides_freqs]

        dataframe = pd.DataFrame(data)

        return dataframe
    
    
    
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

    def encoder(self, df, method='label'):
        df_copy = df.copy()

        if method == 'label':
            le = LabelEncoder()
            for col in df_copy.columns:
                if df_copy[col].dtype == 'object':
                    df_copy[col] = le.fit_transform(df_copy[col])

        elif method == 'onehot':
            df_copy = pd.get_dummies(df_copy, drop_first=False)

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

    def plot_most_corr(self,n=6): 

        corr_matrix = self.df.corr()
        sorted_features = corr_matrix["Label"].abs().sort_values(ascending=False).index

        scatter_matrix(self.df[sorted_features.to_list()[1:n]], figsize=(12, 8))

        plt.tight_layout()
        plt.show()