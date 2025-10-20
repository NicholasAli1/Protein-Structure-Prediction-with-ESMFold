"""
ESMFold Structure Prediction Script
Predicts protein 3D structures from amino acid sequences using Meta's ESMFold.
"""

import torch
import esm
from pathlib import Path
import argparse
from typing import List, Tuple
import time
from biotite.structure.io.pdb import PDBFile
import numpy as np


class ESMFoldPredictor:
    """Wrapper class for ESMFold structure prediction."""
    
    def __init__(self, device: str = None):
        """
        Initialize ESMFold model.
        
        Args:
            device: Device to run model on ('cuda', 'mps', or 'cpu')
        """
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        
        self.device = device
        print(f"Loading ESMFold model on {device}...")
        
        # Load ESMFold model
        self.model = esm.pretrained.esmfold_v1()
        self.model = self.model.eval().to(device)
        
        # Set chunk size for memory efficiency
        self.model.set_chunk_size(128)
        
        print("Model loaded successfully!")
    
    def predict_structure(self, sequence: str, save_path: str = None) -> dict:
        """
        Predict 3D structure for a protein sequence.
        
        Args:
            sequence: Amino acid sequence
            save_path: Path to save PDB file (optional)
            
        Returns:
            Dictionary with structure predictions and confidence scores
        """
        start_time = time.time()
        
        with torch.no_grad():
            output = self.model.infer_pdb(sequence)
        
        prediction_time = time.time() - start_time
        
        # Extract confidence scores (pLDDT)
        with torch.no_grad():
            result = self.model.infer([sequence])
        
        plddt = result['plddt'][0].cpu().numpy()
        mean_plddt = float(plddt.mean())
        
        # Save PDB file if path provided
        if save_path:
            with open(save_path, 'w') as f:
                f.write(output)
            print(f"Structure saved to {save_path}")
        
        return {
            'pdb_string': output,
            'plddt': plddt,
            'mean_plddt': mean_plddt,
            'prediction_time': prediction_time,
            'sequence_length': len(sequence)
        }
    
    def predict_batch(self, sequences: List[Tuple[str, str]], output_dir: str = "predictions"):
        """
        Predict structures for multiple sequences.
        
        Args:
            sequences: List of (id, sequence) tuples
            output_dir: Directory to save predictions
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        results = []
        
        for seq_id, sequence in sequences:
            print(f"\n{'='*60}")
            print(f"Predicting structure for: {seq_id}")
            print(f"Sequence length: {len(sequence)}")
            print(f"{'='*60}")
            
            # Clean sequence ID for filename
            clean_id = seq_id.replace('|', '_').replace('/', '_')
            save_path = output_path / f"{clean_id}.pdb"
            
            try:
                result = self.predict_structure(sequence, save_path=str(save_path))
                
                print(f"Mean pLDDT: {result['mean_plddt']:.2f}")
                print(f"Prediction time: {result['prediction_time']:.2f}s")
                
                results.append({
                    'id': seq_id,
                    'success': True,
                    **result
                })
                
            except Exception as e:
                print(f"Error predicting {seq_id}: {str(e)}")
                results.append({
                    'id': seq_id,
                    'success': False,
                    'error': str(e)
                })
        
        # Save summary
        self._save_summary(results, output_path / "prediction_summary.txt")
        
        return results
    
    def _save_summary(self, results: List[dict], save_path: Path):
        """Save prediction summary to file."""
        with open(save_path, 'w') as f:
            f.write("ESMFold Prediction Summary\n")
            f.write("="*60 + "\n\n")
            
            for result in results:
                f.write(f"ID: {result['id']}\n")
                if result['success']:
                    f.write(f"  Mean pLDDT: {result['mean_plddt']:.2f}\n")
                    f.write(f"  Sequence Length: {result['sequence_length']}\n")
                    f.write(f"  Prediction Time: {result['prediction_time']:.2f}s\n")
                else:
                    f.write(f"  Status: FAILED\n")
                    f.write(f"  Error: {result['error']}\n")
                f.write("\n")
        
        print(f"\nSummary saved to {save_path}")


def parse_fasta(fasta_path: str) -> List[Tuple[str, str]]:
    """
    Parse FASTA file and return list of (id, sequence) tuples.
    
    Args:
        fasta_path: Path to FASTA file
        
    Returns:
        List of (sequence_id, sequence) tuples
    """
    sequences = []
    current_id = None
    current_seq = []
    
    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_id is not None:
                    sequences.append((current_id, ''.join(current_seq)))
                current_id = line[1:]  # Remove '>'
                current_seq = []
            else:
                current_seq.append(line)
        
        # Add last sequence
        if current_id is not None:
            sequences.append((current_id, ''.join(current_seq)))
    
    return sequences


def main():
    parser = argparse.ArgumentParser(description='Predict protein structures using ESMFold')
    parser.add_argument('--input', '-i', type=str, required=True,
                      help='Input FASTA file with protein sequences')
    parser.add_argument('--output', '-o', type=str, default='predictions',
                      help='Output directory for predicted structures')
    parser.add_argument('--device', '-d', type=str, default=None,
                      choices=['cuda', 'mps', 'cpu'],
                      help='Device to run predictions on')
    parser.add_argument('--sequence', '-s', type=str, default=None,
                      help='Single sequence to predict (alternative to --input)')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = ESMFoldPredictor(device=args.device)
    
    # Predict from single sequence or FASTA file
    if args.sequence:
        print("Predicting single sequence...")
        result = predictor.predict_structure(
            args.sequence,
            save_path=f"{args.output}/prediction.pdb"
        )
        print(f"\nMean pLDDT: {result['mean_plddt']:.2f}")
        print(f"Prediction time: {result['prediction_time']:.2f}s")
    else:
        print(f"Loading sequences from {args.input}...")
        sequences = parse_fasta(args.input)
        print(f"Found {len(sequences)} sequences")
        
        # Predict all structures
        results = predictor.predict_batch(sequences, args.output)
        
        # Print final summary
        successful = sum(1 for r in results if r['success'])
        print(f"\n{'='*60}")
        print(f"Prediction complete: {successful}/{len(results)} successful")
        print(f"{'='*60}")


if __name__ == '__main__':
    main()
