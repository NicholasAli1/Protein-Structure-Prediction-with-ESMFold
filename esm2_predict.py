"""
ESM-2 Structure Prediction Script (Mac-compatible)
Predicts protein embeddings and secondary structure using ESM-2 models.
Works on Apple Silicon without CUDA dependencies.
"""

import torch
import esm
from pathlib import Path
import argparse
from typing import List, Tuple
import time
import numpy as np


class ESM2Predictor:
    """Wrapper class for ESM-2 predictions (Mac-compatible)."""
    
    def __init__(self, model_name: str = "esm2_t33_650M_UR50D", device: str = None):
        """
        Initialize ESM-2 model.
        
        Args:
            model_name: ESM-2 model variant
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
        print(f"Loading ESM-2 model ({model_name}) on {device}...")
        
        # Load ESM-2 model
        if model_name == "esm2_t33_650M_UR50D":
            self.model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        elif model_name == "esm2_t30_150M_UR50D":
            self.model, self.alphabet = esm.pretrained.esm2_t30_150M_UR50D()
        elif model_name == "esm2_t12_35M_UR50D":
            self.model, self.alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        self.model = self.model.eval().to(device)
        self.batch_converter = self.alphabet.get_batch_converter()
        
        print("Model loaded successfully!")
        print(f"Model has {sum(p.numel() for p in self.model.parameters())/1e6:.1f}M parameters")
    
    def predict_embeddings(self, sequence: str, seq_id: str = "protein") -> dict:
        """
        Generate protein embeddings and attention maps.
        
        Args:
            sequence: Amino acid sequence
            seq_id: Sequence identifier
            
        Returns:
            Dictionary with embeddings and metadata
        """
        start_time = time.time()
        
        # Prepare data
        data = [(seq_id, sequence)]
        batch_labels, batch_strs, batch_tokens = self.batch_converter(data)
        batch_tokens = batch_tokens.to(self.device)
        
        # Get predictions
        with torch.no_grad():
            results = self.model(batch_tokens, repr_layers=[self.model.num_layers], return_contacts=True)
        
        # Extract results
        token_representations = results["representations"][self.model.num_layers]
        sequence_representations = token_representations[0, 1 : len(sequence) + 1].mean(0)
        
        # Contact predictions (pseudo-structure information)
        contacts = results["contacts"][0].cpu().numpy()
        
        prediction_time = time.time() - start_time
        
        return {
            'sequence_id': seq_id,
            'sequence': sequence,
            'embeddings': token_representations[0, 1 : len(sequence) + 1].cpu().numpy(),
            'sequence_embedding': sequence_representations.cpu().numpy(),
            'contacts': contacts,
            'sequence_length': len(sequence),
            'prediction_time': prediction_time
        }
    
    def predict_batch(self, sequences: List[Tuple[str, str]], output_dir: str = "predictions"):
        """
        Predict embeddings for multiple sequences.
        
        Args:
            sequences: List of (id, sequence) tuples
            output_dir: Directory to save predictions
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        results = []
        
        for seq_id, sequence in sequences:
            print(f"\n{'='*60}")
            print(f"Processing: {seq_id}")
            print(f"Sequence length: {len(sequence)}")
            print(f"{'='*60}")
            
            try:
                result = self.predict_embeddings(sequence, seq_id)
                
                # Save embeddings
                clean_id = seq_id.replace('|', '_').replace('/', '_').replace(' ', '_')
                embed_file = output_path / f"{clean_id}_embeddings.npz"
                
                np.savez(
                    embed_file,
                    embeddings=result['embeddings'],
                    sequence_embedding=result['sequence_embedding'],
                    contacts=result['contacts']
                )
                
                print(f"Embeddings saved to {embed_file}")
                print(f"Embedding dimension: {result['embeddings'].shape}")
                print(f"Prediction time: {result['prediction_time']:.2f}s")
                
                # Save contact map visualization
                self._save_contact_map(result['contacts'], output_path / f"{clean_id}_contacts.png", seq_id)
                
                results.append({
                    'id': seq_id,
                    'success': True,
                    **result
                })
                
            except Exception as e:
                print(f"Error processing {seq_id}: {str(e)}")
                results.append({
                    'id': seq_id,
                    'success': False,
                    'error': str(e)
                })
        
        # Save summary
        self._save_summary(results, output_path / "prediction_summary.txt")
        
        return results
    
    def _save_contact_map(self, contacts, save_path, title):
        """Save contact map visualization."""
        try:
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(10, 9))
            im = ax.imshow(contacts, cmap='Blues')
            ax.set_title(f'Contact Map: {title}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Residue Position')
            ax.set_ylabel('Residue Position')
            plt.colorbar(im, ax=ax, label='Contact Probability')
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Contact map saved to {save_path}")
        except Exception as e:
            print(f"Could not save contact map: {e}")
    
    def _save_summary(self, results: List[dict], save_path: Path):
        """Save prediction summary to file."""
        with open(save_path, 'w') as f:
            f.write("ESM-2 Prediction Summary\n")
            f.write("="*60 + "\n\n")
            
            for result in results:
                f.write(f"ID: {result['id']}\n")
                if result['success']:
                    f.write(f"  Sequence Length: {result['sequence_length']}\n")
                    f.write(f"  Embedding Shape: {result['embeddings'].shape}\n")
                    f.write(f"  Prediction Time: {result['prediction_time']:.2f}s\n")
                else:
                    f.write(f"  Status: FAILED\n")
                    f.write(f"  Error: {result['error']}\n")
                f.write("\n")
        
        print(f"\nSummary saved to {save_path}")


def parse_fasta(fasta_path: str) -> List[Tuple[str, str]]:
    """Parse FASTA file and return list of (id, sequence) tuples."""
    sequences = []
    current_id = None
    current_seq = []
    
    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_id is not None:
                    sequences.append((current_id, ''.join(current_seq)))
                current_id = line[1:]
                current_seq = []
            else:
                current_seq.append(line)
        
        if current_id is not None:
            sequences.append((current_id, ''.join(current_seq)))
    
    return sequences


def main():
    parser = argparse.ArgumentParser(description='Predict protein embeddings using ESM-2 (Mac-compatible)')
    parser.add_argument('--input', '-i', type=str, required=True,
                      help='Input FASTA file with protein sequences')
    parser.add_argument('--output', '-o', type=str, default='predictions',
                      help='Output directory for predictions')
    parser.add_argument('--model', '-m', type=str, default='esm2_t33_650M_UR50D',
                      choices=['esm2_t12_35M_UR50D', 'esm2_t30_150M_UR50D', 'esm2_t33_650M_UR50D'],
                      help='ESM-2 model variant')
    parser.add_argument('--device', '-d', type=str, default=None,
                      choices=['cuda', 'mps', 'cpu'],
                      help='Device to run predictions on')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = ESM2Predictor(model_name=args.model, device=args.device)
    
    # Load sequences
    print(f"\nLoading sequences from {args.input}...")
    sequences = parse_fasta(args.input)
    print(f"Found {len(sequences)} sequences")
    
    # Predict all
    results = predictor.predict_batch(sequences, args.output)
    
    # Print final summary
    successful = sum(1 for r in results if r['success'])
    print(f"\n{'='*60}")
    print(f"Prediction complete: {successful}/{len(results)} successful")
    print(f"Results saved to: {args.output}/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
