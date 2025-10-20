"""
Visualization Utilities for Protein Structures
Provides tools for visualizing predicted structures and metrics.
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse
from typing import List, Dict
import py3Dmol
from biotite.structure.io.pdb import PDBFile
import biotite.structure as struc
from IPython.display import display


class ProteinVisualizer:
    """Visualize protein structures and analysis results."""
    
    def __init__(self):
        """Initialize visualizer."""
        pass
    
    def visualize_structure_3d(
        self,
        pdb_path: str,
        style: str = 'cartoon',
        color_by: str = 'spectrum',
        width: int = 800,
        height: int = 600
    ):
        """
        Visualize 3D protein structure using py3Dmol.
        
        Args:
            pdb_path: Path to PDB file
            style: Visualization style ('cartoon', 'stick', 'sphere', 'line')
            color_by: Color scheme ('spectrum', 'chain', 'ss', 'residue')
            width: Viewer width
            height: Viewer height
        """
        # Read PDB file
        with open(pdb_path, 'r') as f:
            pdb_string = f.read()
        
        # Create viewer
        view = py3Dmol.view(width=width, height=height)
        view.addModel(pdb_string, 'pdb')
        
        # Set style
        if color_by == 'spectrum':
            view.setStyle({style: {'color': 'spectrum'}})
        elif color_by == 'ss':
            view.setStyle({style: {'colorscheme': 'ssPyMol'}})
        elif color_by == 'chain':
            view.setStyle({style: {'colorscheme': 'chain'}})
        else:
            view.setStyle({style: {}})
        
        view.zoomTo()
        
        return view
    
    def plot_plddt_scores(
        self,
        plddt_scores: np.ndarray,
        sequence: str = None,
        save_path: str = None
    ):
        """
        Plot per-residue confidence scores (pLDDT).
        
        Args:
            plddt_scores: Array of pLDDT scores
            sequence: Protein sequence (optional)
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(12, 4))
        
        positions = np.arange(1, len(plddt_scores) + 1)
        
        # Color by confidence level
        colors = []
        for score in plddt_scores:
            if score > 90:
                colors.append('#0053D6')  # Very high (blue)
            elif score > 70:
                colors.append('#65CBF3')  # High (light blue)
            elif score > 50:
                colors.append('#FFDB13')  # Low (yellow)
            else:
                colors.append('#FF7D45')  # Very low (orange)
        
        ax.bar(positions, plddt_scores, color=colors, width=1.0)
        
        # Add confidence thresholds
        ax.axhline(y=90, color='green', linestyle='--', linewidth=1, alpha=0.5, label='Very high')
        ax.axhline(y=70, color='blue', linestyle='--', linewidth=1, alpha=0.5, label='High')
        ax.axhline(y=50, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='Low')
        
        ax.set_xlabel('Residue Position', fontsize=12)
        ax.set_ylabel('pLDDT Score', fontsize=12)
        ax.set_title('Per-Residue Confidence Scores (pLDDT)', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 100)
        ax.legend(loc='lower right')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        return fig
    
    def plot_distance_map(
        self,
        pdb_path: str,
        save_path: str = None
    ):
        """
        Plot pairwise distance map (contact map).
        
        Args:
            pdb_path: Path to PDB file
            save_path: Path to save figure
        """
        # Load structure
        pdb_file = PDBFile.read(pdb_path)
        structure = pdb_file.get_structure()[0]
        
        # Get CA atoms
        ca_atoms = structure[structure.atom_name == "CA"]
        
        # Calculate distance matrix
        coords = ca_atoms.coord
        n_residues = len(coords)
        dist_matrix = np.zeros((n_residues, n_residues))
        
        for i in range(n_residues):
            for j in range(n_residues):
                dist_matrix[i, j] = np.linalg.norm(coords[i] - coords[j])
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 9))
        
        im = ax.imshow(dist_matrix, cmap='viridis_r', vmax=30)
        
        ax.set_xlabel('Residue Position', fontsize=12)
        ax.set_ylabel('Residue Position', fontsize=12)
        ax.set_title('CA-CA Distance Map (Å)', fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Distance (Å)', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        return fig
    
    def plot_evaluation_summary(
        self,
        results: List[Dict],
        save_path: str = None
    ):
        """
        Plot summary of evaluation metrics.
        
        Args:
            results: List of evaluation result dictionaries
            save_path: Path to save figure
        """
        # Filter successful results
        successful = [r for r in results if r.get('success', False)]
        
        if not successful:
            print("No successful results to plot")
            return None
        
        # Extract metrics
        names = [r.get('prediction_file', f'Protein {i}') for i, r in enumerate(successful)]
        rmsds = [r['rmsd'] for r in successful]
        tm_scores = [r['tm_score'] for r in successful]
        gdt_ts = [r['gdt_ts'] for r in successful]
        
        # Create subplots
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # RMSD
        axes[0].bar(range(len(rmsds)), rmsds, color='#FF6B6B')
        axes[0].set_ylabel('RMSD (Å)', fontsize=12)
        axes[0].set_title('Root Mean Square Deviation', fontsize=12, fontweight='bold')
        axes[0].set_xticks(range(len(names)))
        axes[0].set_xticklabels(names, rotation=45, ha='right')
        axes[0].grid(axis='y', alpha=0.3)
        
        # TM-score
        axes[1].bar(range(len(tm_scores)), tm_scores, color='#4ECDC4')
        axes[1].set_ylabel('TM-score', fontsize=12)
        axes[1].set_title('Template Modeling Score', fontsize=12, fontweight='bold')
        axes[1].set_ylim(0, 1)
        axes[1].axhline(y=0.5, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Fold threshold')
        axes[1].set_xticks(range(len(names)))
        axes[1].set_xticklabels(names, rotation=45, ha='right')
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)
        
        # GDT_TS
        axes[2].bar(range(len(gdt_ts)), gdt_ts, color='#95E1D3')
        axes[2].set_ylabel('GDT_TS', fontsize=12)
        axes[2].set_title('Global Distance Test', fontsize=12, fontweight='bold')
        axes[2].set_ylim(0, 100)
        axes[2].set_xticks(range(len(names)))
        axes[2].set_xticklabels(names, rotation=45, ha='right')
        axes[2].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        return fig
    
    def plot_training_history(
        self,
        log_dir: str = 'lightning_logs',
        save_path: str = None
    ):
        """
        Plot training history from TensorBoard logs.
        
        Args:
            log_dir: Path to lightning logs directory
            save_path: Path to save figure
        """
        try:
            from tensorboard.backend.event_processing import event_accumulator
            
            # Find latest version
            log_path = Path(log_dir)
            versions = sorted(log_path.glob('*/version_*'))
            
            if not versions:
                print("No training logs found")
                return None
            
            latest_version = versions[-1]
            event_file = list(latest_version.glob('events.out.tfevents.*'))[0]
            
            # Load events
            ea = event_accumulator.EventAccumulator(str(latest_version))
            ea.Reload()
            
            # Extract scalars
            train_loss = ea.Scalars('train_loss_epoch')
            val_loss = ea.Scalars('val_loss')
            train_acc = ea.Scalars('train_acc_epoch')
            val_acc = ea.Scalars('val_acc')
            
            # Plot
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Loss
            axes[0].plot([x.step for x in train_loss], [x.value for x in train_loss], 
                        label='Train', linewidth=2)
            axes[0].plot([x.step for x in val_loss], [x.value for x in val_loss], 
                        label='Validation', linewidth=2)
            axes[0].set_xlabel('Epoch', fontsize=12)
            axes[0].set_ylabel('Loss', fontsize=12)
            axes[0].set_title('Training and Validation Loss', fontsize=12, fontweight='bold')
            axes[0].legend()
            axes[0].grid(alpha=0.3)
            
            # Accuracy
            axes[1].plot([x.step for x in train_acc], [x.value * 100 for x in train_acc], 
                        label='Train', linewidth=2)
            axes[1].plot([x.step for x in val_acc], [x.value * 100 for x in val_acc], 
                        label='Validation', linewidth=2)
            axes[1].set_xlabel('Epoch', fontsize=12)
            axes[1].set_ylabel('Accuracy (%)', fontsize=12)
            axes[1].set_title('Training and Validation Accuracy', fontsize=12, fontweight='bold')
            axes[1].legend()
            axes[1].grid(alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Figure saved to {save_path}")
            
            return fig
            
        except Exception as e:
            print(f"Error loading training history: {str(e)}")
            return None


def main():
    parser = argparse.ArgumentParser(description='Visualize protein structures and results')
    parser.add_argument('--pdb', type=str, help='PDB file to visualize')
    parser.add_argument('--distance-map', action='store_true', help='Plot distance map')
    parser.add_argument('--training-history', action='store_true', help='Plot training history')
    parser.add_argument('--output', '-o', type=str, default='visualization.png',
                      help='Output file for plot')
    
    args = parser.parse_args()
    
    visualizer = ProteinVisualizer()
    
    if args.pdb:
        if args.distance_map:
            fig = visualizer.plot_distance_map(args.pdb, args.output)
            plt.show()
        else:
            # For 3D visualization, need Jupyter notebook
            print("3D visualization requires Jupyter notebook")
            print("Use: visualizer.visualize_structure_3d('path/to/structure.pdb')")
    
    elif args.training_history:
        fig = visualizer.plot_training_history(save_path=args.output)
        if fig:
            plt.show()
    
    else:
        print("Please specify --pdb or --training-history")


if __name__ == '__main__':
    main()
