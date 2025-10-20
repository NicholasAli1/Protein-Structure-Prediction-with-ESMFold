"""
Demo script showing how to use visualize.py
"""

import numpy as np
import matplotlib.pyplot as plt
from visualize import ProteinVisualizer

# Initialize visualizer
viz = ProteinVisualizer()

print("=" * 60)
print("Protein Structure Visualization Demo")
print("=" * 60)

# Example 1: Plot pLDDT scores (confidence)
print("\n1. Plotting confidence scores...")
# Simulate pLDDT scores
plddt_scores = np.random.uniform(50, 95, 100)  # 100 residues
fig = viz.plot_plddt_scores(
    plddt_scores,
    save_path='demo_plddt.png'
)
plt.close(fig)
print("   ✓ Saved to: demo_plddt.png")

# Example 2: Load and visualize contact predictions from ESM-2
print("\n2. Visualizing contact predictions from ESM-2...")
data = np.load('predictions/sp_P62988_UB_HUMAN_Ubiquitin_embeddings.npz')
contacts = data['contacts']
embeddings = data['embeddings']

print(f"   - Loaded embeddings: {embeddings.shape}")
print(f"   - Loaded contacts: {contacts.shape}")

# Plot contact map
fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(contacts, cmap='Blues')
ax.set_title('Ubiquitin Contact Predictions', fontsize=14, fontweight='bold')
ax.set_xlabel('Residue Position')
ax.set_ylabel('Residue Position')
plt.colorbar(im, ax=ax, label='Contact Probability')
plt.tight_layout()
plt.savefig('demo_contacts.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ Saved to: demo_contacts.png")

# Example 3: Analyze embeddings
print("\n3. Analyzing embeddings...")
# Calculate per-residue embedding norms
embedding_norms = np.linalg.norm(embeddings, axis=1)

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(range(1, len(embedding_norms) + 1), embedding_norms, linewidth=2)
ax.set_xlabel('Residue Position', fontsize=12)
ax.set_ylabel('Embedding Magnitude', fontsize=12)
ax.set_title('Per-Residue Embedding Magnitudes', fontsize=14, fontweight='bold')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('demo_embedding_norms.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ Saved to: demo_embedding_norms.png")

# Example 4: Compare multiple proteins
print("\n4. Comparing multiple proteins...")
proteins = {
    'Ubiquitin': 'sp_P62988_UB_HUMAN_Ubiquitin_embeddings.npz',
    'Insulin': 'sp_P01308_INS_HUMAN_Insulin_embeddings.npz',
    'p53': 'sp_P04637_P53_HUMAN_Cellular_tumor_antigen_p53_embeddings.npz'
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, (name, filename) in enumerate(proteins.items()):
    data = np.load(f'predictions/{filename}')
    contacts = data['contacts']
    
    im = axes[i].imshow(contacts, cmap='Blues')
    axes[i].set_title(name, fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Residue')
    axes[i].set_ylabel('Residue')

plt.tight_layout()
plt.savefig('demo_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✓ Saved to: demo_comparison.png")

# Example 5: Create evaluation summary visualization
print("\n5. Creating evaluation summary...")
# Simulate some evaluation results
results = [
    {'prediction_file': 'Ubiquitin', 'success': True, 'rmsd': 2.5, 'tm_score': 0.87, 'gdt_ts': 85.3},
    {'prediction_file': 'Insulin', 'success': True, 'rmsd': 1.8, 'tm_score': 0.92, 'gdt_ts': 91.2},
    {'prediction_file': 'p53', 'success': True, 'rmsd': 3.2, 'tm_score': 0.78, 'gdt_ts': 78.5}
]

fig = viz.plot_evaluation_summary(results, save_path='demo_evaluation.png')
if fig:
    plt.close(fig)
    print("   ✓ Saved to: demo_evaluation.png")

print("\n" + "=" * 60)
print("Demo complete! Generated visualizations:")
print("  - demo_plddt.png (confidence scores)")
print("  - demo_contacts.png (contact predictions)")
print("  - demo_embedding_norms.png (embedding analysis)")
print("  - demo_comparison.png (multi-protein comparison)")
print("  - demo_evaluation.png (evaluation metrics)")
print("=" * 60)
print("\nOpen them with: open demo_*.png")
