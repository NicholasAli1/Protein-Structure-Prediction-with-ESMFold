"""
Data Utilities for Protein Structure Prediction
Tools for downloading, processing, and preparing protein datasets.
"""

import requests
from pathlib import Path
from typing import List, Dict, Tuple
from Bio import SeqIO, Entrez
from Bio.PDB import PDBList, PDBIO, Select
import gzip
import shutil
import argparse


class DatasetDownloader:
    """Download and prepare protein datasets."""
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize downloader.
        
        Args:
            data_dir: Directory to store downloaded data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True, parents=True)
        
        # Configure Entrez
        Entrez.email = "your_email@example.com"  # Replace with actual email
    
    def download_pdb_structure(self, pdb_id: str, output_dir: str = None) -> str:
        """
        Download PDB structure from RCSB.
        
        Args:
            pdb_id: PDB identifier (e.g., '1UBQ')
            output_dir: Output directory
            
        Returns:
            Path to downloaded PDB file
        """
        if output_dir is None:
            output_dir = self.data_dir / "pdb_structures"
        
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        print(f"Downloading PDB structure: {pdb_id}")
        
        pdbl = PDBList()
        pdb_file = pdbl.retrieve_pdb_file(
            pdb_id,
            file_format='pdb',
            pdir=str(output_dir)
        )
        
        # Rename to standard format
        new_path = output_dir / f"{pdb_id}.pdb"
        if Path(pdb_file).exists() and not new_path.exists():
            shutil.move(pdb_file, new_path)
            pdb_file = str(new_path)
        
        print(f"Saved to: {pdb_file}")
        return pdb_file
    
    def download_uniprot_sequence(self, uniprot_id: str, output_file: str = None) -> str:
        """
        Download protein sequence from UniProt.
        
        Args:
            uniprot_id: UniProt identifier
            output_file: Output FASTA file
            
        Returns:
            Path to FASTA file
        """
        if output_file is None:
            output_file = self.data_dir / f"{uniprot_id}.fasta"
        
        url = f"https://www.uniprot.org/uniprot/{uniprot_id}.fasta"
        
        print(f"Downloading UniProt sequence: {uniprot_id}")
        response = requests.get(url)
        
        if response.status_code == 200:
            with open(output_file, 'w') as f:
                f.write(response.text)
            print(f"Saved to: {output_file}")
            return str(output_file)
        else:
            print(f"Error: Could not download {uniprot_id}")
            return None
    
    def batch_download_pdbs(self, pdb_ids: List[str], output_dir: str = None):
        """
        Download multiple PDB structures.
        
        Args:
            pdb_ids: List of PDB identifiers
            output_dir: Output directory
        """
        print(f"Downloading {len(pdb_ids)} PDB structures...")
        
        for pdb_id in pdb_ids:
            try:
                self.download_pdb_structure(pdb_id, output_dir)
            except Exception as e:
                print(f"Failed to download {pdb_id}: {str(e)}")
        
        print("Batch download complete!")


class DataProcessor:
    """Process and prepare protein data for training."""
    
    def __init__(self):
        """Initialize processor."""
        pass
    
    def filter_sequences_by_length(
        self,
        fasta_file: str,
        min_length: int = 50,
        max_length: int = 1000,
        output_file: str = None
    ) -> int:
        """
        Filter sequences by length.
        
        Args:
            fasta_file: Input FASTA file
            min_length: Minimum sequence length
            max_length: Maximum sequence length
            output_file: Output FASTA file
            
        Returns:
            Number of sequences kept
        """
        if output_file is None:
            output_file = Path(fasta_file).stem + "_filtered.fasta"
        
        kept = 0
        filtered = 0
        
        with open(output_file, 'w') as out_f:
            for record in SeqIO.parse(fasta_file, "fasta"):
                seq_len = len(record.seq)
                if min_length <= seq_len <= max_length:
                    SeqIO.write(record, out_f, "fasta")
                    kept += 1
                else:
                    filtered += 1
        
        print(f"Kept {kept} sequences, filtered {filtered}")
        print(f"Saved to: {output_file}")
        
        return kept
    
    def remove_duplicates(
        self,
        fasta_file: str,
        output_file: str = None,
        identity_threshold: float = 0.9
    ) -> int:
        """
        Remove duplicate sequences.
        
        Args:
            fasta_file: Input FASTA file
            output_file: Output FASTA file
            identity_threshold: Sequence identity threshold (0-1)
            
        Returns:
            Number of unique sequences
        """
        if output_file is None:
            output_file = Path(fasta_file).stem + "_unique.fasta"
        
        sequences = {}
        
        # Read all sequences
        for record in SeqIO.parse(fasta_file, "fasta"):
            seq_str = str(record.seq)
            if seq_str not in sequences:
                sequences[seq_str] = record
        
        # Write unique sequences
        with open(output_file, 'w') as out_f:
            for record in sequences.values():
                SeqIO.write(record, out_f, "fasta")
        
        print(f"Found {len(sequences)} unique sequences")
        print(f"Saved to: {output_file}")
        
        return len(sequences)
    
    def split_dataset(
        self,
        fasta_file: str,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        output_prefix: str = None
    ) -> Tuple[str, str, str]:
        """
        Split dataset into train/val/test sets.
        
        Args:
            fasta_file: Input FASTA file
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            test_ratio: Test set ratio
            output_prefix: Prefix for output files
            
        Returns:
            Paths to train, val, test files
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
        
        if output_prefix is None:
            output_prefix = Path(fasta_file).stem
        
        # Read all sequences
        sequences = list(SeqIO.parse(fasta_file, "fasta"))
        n_total = len(sequences)
        
        # Calculate split indices
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        # Split
        train_seqs = sequences[:n_train]
        val_seqs = sequences[n_train:n_train + n_val]
        test_seqs = sequences[n_train + n_val:]
        
        # Write splits
        train_file = f"{output_prefix}_train.fasta"
        val_file = f"{output_prefix}_val.fasta"
        test_file = f"{output_prefix}_test.fasta"
        
        SeqIO.write(train_seqs, train_file, "fasta")
        SeqIO.write(val_seqs, val_file, "fasta")
        SeqIO.write(test_seqs, test_file, "fasta")
        
        print(f"Split {n_total} sequences:")
        print(f"  Train: {len(train_seqs)} ({train_file})")
        print(f"  Val: {len(val_seqs)} ({val_file})")
        print(f"  Test: {len(test_seqs)} ({test_file})")
        
        return train_file, val_file, test_file
    
    def extract_ca_atoms(
        self,
        pdb_file: str,
        output_file: str = None
    ) -> str:
        """
        Extract CA atoms from PDB file.
        
        Args:
            pdb_file: Input PDB file
            output_file: Output PDB file with CA atoms only
            
        Returns:
            Path to output file
        """
        if output_file is None:
            output_file = Path(pdb_file).stem + "_ca.pdb"
        
        class CASelect(Select):
            def accept_atom(self, atom):
                return atom.get_name() == 'CA'
        
        from Bio.PDB import PDBParser
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('protein', pdb_file)
        
        io = PDBIO()
        io.set_structure(structure)
        io.save(output_file, CASelect())
        
        print(f"Extracted CA atoms to: {output_file}")
        return output_file


class SequenceAnalyzer:
    """Analyze protein sequences."""
    
    def __init__(self):
        """Initialize analyzer."""
        pass
    
    def calculate_statistics(self, fasta_file: str) -> Dict:
        """
        Calculate dataset statistics.
        
        Args:
            fasta_file: FASTA file
            
        Returns:
            Dictionary with statistics
        """
        sequences = list(SeqIO.parse(fasta_file, "fasta"))
        lengths = [len(seq.seq) for seq in sequences]
        
        stats = {
            'n_sequences': len(sequences),
            'min_length': min(lengths),
            'max_length': max(lengths),
            'mean_length': sum(lengths) / len(lengths),
            'median_length': sorted(lengths)[len(lengths) // 2]
        }
        
        # Amino acid composition
        aa_counts = {}
        for seq in sequences:
            for aa in str(seq.seq):
                aa_counts[aa] = aa_counts.get(aa, 0) + 1
        
        total_aa = sum(aa_counts.values())
        aa_freq = {aa: count / total_aa for aa, count in aa_counts.items()}
        
        stats['aa_composition'] = aa_freq
        
        return stats
    
    def print_statistics(self, fasta_file: str):
        """Print dataset statistics."""
        stats = self.calculate_statistics(fasta_file)
        
        print(f"\nDataset Statistics: {fasta_file}")
        print("=" * 60)
        print(f"Number of sequences: {stats['n_sequences']}")
        print(f"Length range: {stats['min_length']} - {stats['max_length']}")
        print(f"Mean length: {stats['mean_length']:.1f}")
        print(f"Median length: {stats['median_length']}")
        print("\nTop 5 amino acids:")
        sorted_aa = sorted(stats['aa_composition'].items(), key=lambda x: x[1], reverse=True)
        for aa, freq in sorted_aa[:5]:
            print(f"  {aa}: {freq*100:.2f}%")


def main():
    parser = argparse.ArgumentParser(description='Protein data utilities')
    parser.add_argument('--download-pdb', type=str, help='Download PDB structure')
    parser.add_argument('--download-uniprot', type=str, help='Download UniProt sequence')
    parser.add_argument('--filter', type=str, help='Filter sequences by length')
    parser.add_argument('--min-length', type=int, default=50, help='Minimum length')
    parser.add_argument('--max-length', type=int, default=1000, help='Maximum length')
    parser.add_argument('--split', type=str, help='Split dataset')
    parser.add_argument('--stats', type=str, help='Calculate statistics')
    parser.add_argument('--output', '-o', type=str, help='Output file/directory')
    
    args = parser.parse_args()
    
    if args.download_pdb:
        downloader = DatasetDownloader()
        downloader.download_pdb_structure(args.download_pdb, args.output)
    
    elif args.download_uniprot:
        downloader = DatasetDownloader()
        downloader.download_uniprot_sequence(args.download_uniprot, args.output)
    
    elif args.filter:
        processor = DataProcessor()
        processor.filter_sequences_by_length(
            args.filter,
            args.min_length,
            args.max_length,
            args.output
        )
    
    elif args.split:
        processor = DataProcessor()
        processor.split_dataset(args.split, output_prefix=args.output)
    
    elif args.stats:
        analyzer = SequenceAnalyzer()
        analyzer.print_statistics(args.stats)
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
