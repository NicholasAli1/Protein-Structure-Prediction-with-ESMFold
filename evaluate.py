"""
Evaluation Script for Protein Structure Predictions
Calculates RMSD and TM-score metrics against experimental PDB structures.
"""

import torch
import numpy as np
from pathlib import Path
import argparse
from typing import Dict, List, Tuple
from biotite.structure.io.pdb import PDBFile
from biotite.structure import AtomArray, superimpose
import biotite.structure as struc
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')


class StructureEvaluator:
    """Evaluate predicted protein structures against experimental structures."""
    
    def __init__(self):
        """Initialize evaluator."""
        pass
    
    def load_structure(self, pdb_path: str, model: int = 0) -> AtomArray:
        """
        Load protein structure from PDB file.
        
        Args:
            pdb_path: Path to PDB file
            model: Model number to load (for NMR structures)
            
        Returns:
            AtomArray with CA atoms
        """
        pdb_file = PDBFile.read(pdb_path)
        structure = pdb_file.get_structure(model=model)
        
        # Get first model if multiple
        if structure.stack_depth() == 2:
            structure = structure[0]
        
        # Extract CA atoms only
        ca_atoms = structure[structure.atom_name == "CA"]
        
        return ca_atoms
    
    def calculate_rmsd(self, predicted: AtomArray, reference: AtomArray) -> float:
        """
        Calculate RMSD between predicted and reference structures.
        
        Args:
            predicted: Predicted structure (CA atoms)
            reference: Reference structure (CA atoms)
            
        Returns:
            RMSD value in Angstroms
        """
        # Ensure same length
        min_len = min(len(predicted), len(reference))
        predicted = predicted[:min_len]
        reference = reference[:min_len]
        
        # Superimpose structures
        predicted_superimposed, _ = superimpose(reference, predicted)
        
        # Calculate RMSD
        rmsd = struc.rmsd(reference, predicted_superimposed)
        
        return float(rmsd)
    
    def calculate_tm_score(self, predicted: AtomArray, reference: AtomArray) -> float:
        """
        Calculate TM-score between predicted and reference structures.
        
        TM-score is a metric for measuring structural similarity that is length-independent.
        Score ranges from 0 to 1, where 1 indicates perfect match.
        
        Args:
            predicted: Predicted structure (CA atoms)
            reference: Reference structure (CA atoms)
            
        Returns:
            TM-score value (0-1)
        """
        # Get coordinates
        min_len = min(len(predicted), len(reference))
        predicted = predicted[:min_len]
        reference = reference[:min_len]
        
        # Superimpose
        predicted_superimposed, _ = superimpose(reference, predicted)
        
        # Get coordinates
        pred_coords = predicted_superimposed.coord
        ref_coords = reference.coord
        
        # Calculate pairwise distances
        distances = np.sqrt(np.sum((pred_coords - ref_coords)**2, axis=1))
        
        # TM-score normalization factor
        L = len(reference)
        if L <= 15:
            d0 = 0.5
        else:
            d0 = 1.24 * (L - 15)**(1/3) - 1.8
        
        # Calculate TM-score
        tm_score = np.sum(1 / (1 + (distances / d0)**2)) / L
        
        return float(tm_score)
    
    def calculate_gdt_ts(self, predicted: AtomArray, reference: AtomArray) -> float:
        """
        Calculate GDT_TS (Global Distance Test - Total Score).
        
        GDT_TS is the average of percentages of residues under distance cutoffs
        of 1, 2, 4, and 8 Angstroms after optimal superposition.
        
        Args:
            predicted: Predicted structure (CA atoms)
            reference: Reference structure (CA atoms)
            
        Returns:
            GDT_TS value (0-100)
        """
        min_len = min(len(predicted), len(reference))
        predicted = predicted[:min_len]
        reference = reference[:min_len]
        
        # Superimpose
        predicted_superimposed, _ = superimpose(reference, predicted)
        
        # Get coordinates
        pred_coords = predicted_superimposed.coord
        ref_coords = reference.coord
        
        # Calculate distances
        distances = np.sqrt(np.sum((pred_coords - ref_coords)**2, axis=1))
        
        # Calculate percentages under each cutoff
        cutoffs = [1.0, 2.0, 4.0, 8.0]
        percentages = [100 * np.sum(distances < cutoff) / len(distances) for cutoff in cutoffs]
        
        # GDT_TS is the average
        gdt_ts = np.mean(percentages)
        
        return float(gdt_ts)
    
    def calculate_per_residue_lddt(
        self,
        predicted: AtomArray,
        reference: AtomArray,
        cutoff: float = 15.0
    ) -> np.ndarray:
        """
        Calculate per-residue lDDT (local Distance Difference Test).
        
        Args:
            predicted: Predicted structure (CA atoms)
            reference: Reference structure (CA atoms)
            cutoff: Distance cutoff for local environment (default 15 Angstroms)
            
        Returns:
            Array of per-residue lDDT scores (0-1)
        """
        min_len = min(len(predicted), len(reference))
        predicted = predicted[:min_len]
        reference = reference[:min_len]
        
        # Get coordinates
        pred_coords = predicted.coord
        ref_coords = reference.coord
        
        # Calculate distance matrices
        pred_dist = cdist(pred_coords, pred_coords)
        ref_dist = cdist(ref_coords, ref_coords)
        
        # Per-residue lDDT
        lddt_scores = np.zeros(len(reference))
        thresholds = [0.5, 1.0, 2.0, 4.0]
        
        for i in range(len(reference)):
            # Find neighbors within cutoff
            neighbors = ref_dist[i] < cutoff
            neighbors[i] = False  # Exclude self
            
            if np.sum(neighbors) == 0:
                lddt_scores[i] = 0
                continue
            
            # Calculate difference in distances
            dist_diff = np.abs(pred_dist[i, neighbors] - ref_dist[i, neighbors])
            
            # Count distances within each threshold
            preserved = np.mean([np.sum(dist_diff < t) / len(dist_diff) for t in thresholds])
            lddt_scores[i] = preserved
        
        return lddt_scores
    
    def evaluate_prediction(
        self,
        predicted_pdb: str,
        reference_pdb: str
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of a predicted structure.
        
        Args:
            predicted_pdb: Path to predicted PDB file
            reference_pdb: Path to reference (experimental) PDB file
            
        Returns:
            Dictionary with all evaluation metrics
        """
        print(f"\nEvaluating: {Path(predicted_pdb).name}")
        print(f"Reference: {Path(reference_pdb).name}")
        
        try:
            # Load structures
            predicted = self.load_structure(predicted_pdb)
            reference = self.load_structure(reference_pdb)
            
            print(f"Predicted length: {len(predicted)}")
            print(f"Reference length: {len(reference)}")
            
            # Calculate metrics
            rmsd = self.calculate_rmsd(predicted, reference)
            tm_score = self.calculate_tm_score(predicted, reference)
            gdt_ts = self.calculate_gdt_ts(predicted, reference)
            lddt_scores = self.calculate_per_residue_lddt(predicted, reference)
            mean_lddt = float(np.mean(lddt_scores))
            
            results = {
                'rmsd': rmsd,
                'tm_score': tm_score,
                'gdt_ts': gdt_ts,
                'mean_lddt': mean_lddt,
                'predicted_length': len(predicted),
                'reference_length': len(reference),
                'success': True
            }
            
            print(f"RMSD: {rmsd:.2f} Å")
            print(f"TM-score: {tm_score:.4f}")
            print(f"GDT_TS: {gdt_ts:.2f}")
            print(f"Mean lDDT: {mean_lddt:.4f}")
            
            return results
            
        except Exception as e:
            print(f"Error: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def evaluate_batch(
        self,
        prediction_dir: str,
        reference_dir: str,
        output_file: str = "evaluation_results.txt"
    ) -> List[Dict]:
        """
        Evaluate multiple predictions against reference structures.
        
        Args:
            prediction_dir: Directory containing predicted PDB files
            reference_dir: Directory containing reference PDB files
            output_file: Output file for results
            
        Returns:
            List of evaluation results
        """
        pred_dir = Path(prediction_dir)
        ref_dir = Path(reference_dir)
        
        # Get all prediction files
        pred_files = sorted(pred_dir.glob("*.pdb"))
        
        print(f"\nFound {len(pred_files)} predictions to evaluate")
        print(f"{'='*60}")
        
        results = []
        
        for pred_file in pred_files:
            # Try to find matching reference file
            ref_file = ref_dir / pred_file.name
            
            if not ref_file.exists():
                # Try common naming variations
                base_name = pred_file.stem.split('_')[0]
                possible_refs = list(ref_dir.glob(f"{base_name}*.pdb"))
                if possible_refs:
                    ref_file = possible_refs[0]
                else:
                    print(f"Warning: No reference found for {pred_file.name}")
                    continue
            
            # Evaluate
            result = self.evaluate_prediction(str(pred_file), str(ref_file))
            result['prediction_file'] = pred_file.name
            result['reference_file'] = ref_file.name
            results.append(result)
        
        # Save results
        self._save_results(results, output_file)
        
        # Print summary
        self._print_summary(results)
        
        return results
    
    def _save_results(self, results: List[Dict], output_file: str):
        """Save evaluation results to file."""
        with open(output_file, 'w') as f:
            f.write("Protein Structure Evaluation Results\n")
            f.write("="*80 + "\n\n")
            
            for result in results:
                f.write(f"Prediction: {result.get('prediction_file', 'N/A')}\n")
                f.write(f"Reference: {result.get('reference_file', 'N/A')}\n")
                
                if result.get('success'):
                    f.write(f"  RMSD: {result['rmsd']:.2f} Å\n")
                    f.write(f"  TM-score: {result['tm_score']:.4f}\n")
                    f.write(f"  GDT_TS: {result['gdt_ts']:.2f}\n")
                    f.write(f"  Mean lDDT: {result['mean_lddt']:.4f}\n")
                else:
                    f.write(f"  Status: FAILED\n")
                    f.write(f"  Error: {result.get('error', 'Unknown')}\n")
                
                f.write("\n")
            
            # Overall statistics
            successful = [r for r in results if r.get('success')]
            if successful:
                f.write("\n" + "="*80 + "\n")
                f.write("Overall Statistics\n")
                f.write("="*80 + "\n")
                f.write(f"Successful evaluations: {len(successful)}/{len(results)}\n")
                f.write(f"Mean RMSD: {np.mean([r['rmsd'] for r in successful]):.2f} Å\n")
                f.write(f"Mean TM-score: {np.mean([r['tm_score'] for r in successful]):.4f}\n")
                f.write(f"Mean GDT_TS: {np.mean([r['gdt_ts'] for r in successful]):.2f}\n")
                f.write(f"Mean lDDT: {np.mean([r['mean_lddt'] for r in successful]):.4f}\n")
        
        print(f"\nResults saved to {output_file}")
    
    def _print_summary(self, results: List[Dict]):
        """Print evaluation summary."""
        print(f"\n{'='*60}")
        print("Evaluation Summary")
        print(f"{'='*60}")
        
        successful = [r for r in results if r.get('success')]
        
        if successful:
            print(f"Successful: {len(successful)}/{len(results)}")
            print(f"\nMean Metrics:")
            print(f"  RMSD: {np.mean([r['rmsd'] for r in successful]):.2f} Å")
            print(f"  TM-score: {np.mean([r['tm_score'] for r in successful]):.4f}")
            print(f"  GDT_TS: {np.mean([r['gdt_ts'] for r in successful]):.2f}")
            print(f"  Mean lDDT: {np.mean([r['mean_lddt'] for r in successful]):.4f}")
        else:
            print("No successful evaluations")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate protein structure predictions against experimental structures'
    )
    parser.add_argument('--predicted', '-p', type=str, required=True,
                      help='Predicted PDB file or directory')
    parser.add_argument('--reference', '-r', type=str, required=True,
                      help='Reference PDB file or directory')
    parser.add_argument('--output', '-o', type=str, default='evaluation_results.txt',
                      help='Output file for results')
    
    args = parser.parse_args()
    
    evaluator = StructureEvaluator()
    
    pred_path = Path(args.predicted)
    ref_path = Path(args.reference)
    
    if pred_path.is_file() and ref_path.is_file():
        # Single file evaluation
        result = evaluator.evaluate_prediction(args.predicted, args.reference)
        
    elif pred_path.is_dir() and ref_path.is_dir():
        # Batch evaluation
        evaluator.evaluate_batch(args.predicted, args.reference, args.output)
        
    else:
        print("Error: Both paths must be files or both must be directories")
        return


if __name__ == '__main__':
    main()
