"""
Fine-tuning ESM Protein Language Model for Secondary Structure Prediction
Uses PyTorch Lightning for reproducible training and experiment tracking.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
import esm
import argparse
from pathlib import Path
from typing import Dict, Tuple, List
import numpy as np
from Bio import SeqIO


# Secondary structure mapping: 8 states to 3 states (Helix, Sheet, Coil)
SS8_TO_SS3 = {
    'H': 0,  # Alpha helix -> Helix
    'G': 0,  # 3-10 helix -> Helix
    'I': 0,  # Pi helix -> Helix
    'E': 1,  # Extended strand -> Sheet
    'B': 1,  # Beta bridge -> Sheet
    'T': 2,  # Turn -> Coil
    'S': 2,  # Bend -> Coil
    'C': 2   # Coil -> Coil
}


class ProteinDataset(Dataset):
    """Dataset for protein sequences with secondary structure labels."""
    
    def __init__(self, sequences: List[str], labels: List[str], max_length: int = 1024):
        """
        Args:
            sequences: List of protein sequences
            labels: List of secondary structure labels (same length as sequences)
            max_length: Maximum sequence length
        """
        self.sequences = sequences
        self.labels = labels
        self.max_length = max_length
        
        # Filter sequences that are too long
        valid_indices = [i for i, seq in enumerate(sequences) if len(seq) <= max_length]
        self.sequences = [sequences[i] for i in valid_indices]
        self.labels = [labels[i] for i in valid_indices]
        
        print(f"Loaded {len(self.sequences)} sequences (filtered {len(sequences) - len(self.sequences)} too long)")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        label = self.labels[idx]
        
        # Convert secondary structure labels to indices
        ss_indices = torch.tensor([SS8_TO_SS3.get(ss, 2) for ss in label], dtype=torch.long)
        
        return {
            'sequence': sequence,
            'ss_labels': ss_indices,
            'length': len(sequence)
        }


class ESMFineTuneModel(pl.LightningModule):
    """PyTorch Lightning module for fine-tuning ESM on secondary structure prediction."""
    
    def __init__(
        self,
        model_name: str = "esm2_t12_35M_UR50D",
        num_classes: int = 3,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        dropout: float = 0.1,
        freeze_layers: int = 0
    ):
        """
        Args:
            model_name: ESM model variant to use
            num_classes: Number of secondary structure classes (3 for H/E/C)
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
            dropout: Dropout rate
            freeze_layers: Number of transformer layers to freeze
        """
        super().__init__()
        self.save_hyperparameters()
        
        # Load pretrained ESM model
        if model_name == "esm2_t12_35M_UR50D":
            self.esm_model, self.alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        elif model_name == "esm2_t30_150M_UR50D":
            self.esm_model, self.alphabet = esm.pretrained.esm2_t30_150M_UR50D()
        elif model_name == "esm2_t33_650M_UR50D":
            self.esm_model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        self.batch_converter = self.alphabet.get_batch_converter()
        
        # Freeze specified number of layers
        if freeze_layers > 0:
            for i, layer in enumerate(self.esm_model.layers):
                if i < freeze_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
        
        # Get embedding dimension
        embed_dim = self.esm_model.embed_dim
        
        # Classification head for secondary structure prediction
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        # Metrics
        self.train_acc = []
        self.val_acc = []
    
    def forward(self, tokens):
        """Forward pass through ESM and classification head."""
        # Get ESM representations
        results = self.esm_model(tokens, repr_layers=[self.esm_model.num_layers])
        representations = results["representations"][self.esm_model.num_layers]
        
        # Predict secondary structure
        logits = self.classifier(representations)
        
        return logits
    
    def training_step(self, batch, batch_idx):
        """Training step."""
        sequences = batch['sequence']
        labels = batch['ss_labels']
        lengths = batch['length']
        
        # Convert sequences to tokens
        data = [(f"seq_{i}", seq) for i, seq in enumerate(sequences)]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device)
        
        # Forward pass
        logits = self(tokens)
        
        # Calculate loss (ignore padding and special tokens)
        loss = 0
        correct = 0
        total = 0
        
        for i, length in enumerate(lengths):
            # Skip special tokens (first and last)
            seq_logits = logits[i, 1:length+1]
            seq_labels = labels[i][:length].to(self.device)
            
            loss += F.cross_entropy(seq_logits, seq_labels)
            
            # Calculate accuracy
            preds = seq_logits.argmax(dim=-1)
            correct += (preds == seq_labels).sum().item()
            total += length
        
        loss = loss / len(sequences)
        accuracy = correct / total if total > 0 else 0
        
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log('train_acc', accuracy, prog_bar=True, on_step=False, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step."""
        sequences = batch['sequence']
        labels = batch['ss_labels']
        lengths = batch['length']
        
        # Convert sequences to tokens
        data = [(f"seq_{i}", seq) for i, seq in enumerate(sequences)]
        _, _, tokens = self.batch_converter(data)
        tokens = tokens.to(self.device)
        
        # Forward pass
        logits = self(tokens)
        
        # Calculate loss and accuracy
        loss = 0
        correct = 0
        total = 0
        
        for i, length in enumerate(lengths):
            seq_logits = logits[i, 1:length+1]
            seq_labels = labels[i][:length].to(self.device)
            
            loss += F.cross_entropy(seq_logits, seq_labels)
            
            preds = seq_logits.argmax(dim=-1)
            correct += (preds == seq_labels).sum().item()
            total += length
        
        loss = loss / len(sequences)
        accuracy = correct / total if total > 0 else 0
        
        self.log('val_loss', loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log('val_acc', accuracy, prog_bar=True, on_step=False, on_epoch=True)
        
        return {'val_loss': loss, 'val_acc': accuracy}
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        # Separate parameters for ESM and classifier
        esm_params = []
        classifier_params = []
        
        for name, param in self.named_parameters():
            if param.requires_grad:
                if 'classifier' in name:
                    classifier_params.append(param)
                else:
                    esm_params.append(param)
        
        # Use different learning rates for ESM and classifier
        optimizer = torch.optim.AdamW([
            {'params': esm_params, 'lr': self.hparams.learning_rate},
            {'params': classifier_params, 'lr': self.hparams.learning_rate * 10}
        ], weight_decay=self.hparams.weight_decay)
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=3,
            verbose=True
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss'
            }
        }


def collate_fn(batch):
    """Custom collate function for variable-length sequences."""
    return {
        'sequence': [item['sequence'] for item in batch],
        'ss_labels': [item['ss_labels'] for item in batch],
        'length': torch.tensor([item['length'] for item in batch])
    }


def load_data(data_path: str, split_ratio: float = 0.9) -> Tuple[ProteinDataset, ProteinDataset]:
    """
    Load protein sequence data with secondary structure labels.
    
    Args:
        data_path: Path to data file or directory
        split_ratio: Train/validation split ratio
        
    Returns:
        train_dataset, val_dataset
    """
    # For demonstration, create synthetic data
    # In practice, you would load from files like CB513, CASP, etc.
    
    print("Loading data...")
    sequences = []
    labels = []
    
    # Try to load from FASTA file
    data_path = Path(data_path)
    if data_path.is_file() and data_path.suffix in ['.fasta', '.fa']:
        for record in SeqIO.parse(data_path, "fasta"):
            sequences.append(str(record.seq))
            # Generate synthetic labels (in practice, load real labels)
            labels.append('C' * len(record.seq))
    else:
        # Generate synthetic training data
        print("Generating synthetic training data...")
        np.random.seed(42)
        for _ in range(1000):
            length = np.random.randint(50, 400)
            # Random sequence
            seq = ''.join(np.random.choice(list('ACDEFGHIKLMNPQRSTVWY'), length))
            # Random secondary structure (biased towards realistic distribution)
            ss = ''.join(np.random.choice(['H', 'E', 'C'], length, p=[0.3, 0.2, 0.5]))
            sequences.append(seq)
            labels.append(ss)
    
    # Split into train and validation
    split_idx = int(len(sequences) * split_ratio)
    train_sequences = sequences[:split_idx]
    train_labels = labels[:split_idx]
    val_sequences = sequences[split_idx:]
    val_labels = labels[split_idx:]
    
    train_dataset = ProteinDataset(train_sequences, train_labels)
    val_dataset = ProteinDataset(val_sequences, val_labels)
    
    return train_dataset, val_dataset


def main():
    parser = argparse.ArgumentParser(description='Fine-tune ESM for secondary structure prediction')
    parser.add_argument('--data', type=str, default='data',
                      help='Path to training data')
    parser.add_argument('--model', type=str, default='esm2_t12_35M_UR50D',
                      choices=['esm2_t12_35M_UR50D', 'esm2_t30_150M_UR50D', 'esm2_t33_650M_UR50D'],
                      help='ESM model variant')
    parser.add_argument('--batch-size', type=int, default=4,
                      help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                      help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                      help='Learning rate')
    parser.add_argument('--freeze-layers', type=int, default=0,
                      help='Number of ESM layers to freeze')
    parser.add_argument('--output-dir', type=str, default='checkpoints',
                      help='Output directory for checkpoints')
    parser.add_argument('--gpus', type=int, default=1,
                      help='Number of GPUs to use')
    
    args = parser.parse_args()
    
    # Load data
    train_dataset, val_dataset = load_data(args.data)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Initialize model
    model = ESMFineTuneModel(
        model_name=args.model,
        learning_rate=args.lr,
        freeze_layers=args.freeze_layers
    )
    
    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=args.output_dir,
        filename='esm-{epoch:02d}-{val_acc:.3f}',
        monitor='val_acc',
        mode='max',
        save_top_k=3,
        verbose=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor='val_loss',
        patience=10,
        mode='min',
        verbose=True
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    
    # Setup logger
    logger = TensorBoardLogger('lightning_logs', name='esm_finetune')
    
    # Initialize trainer
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator='auto',
        devices=args.gpus if torch.cuda.is_available() or torch.backends.mps.is_available() else 1,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        logger=logger,
        gradient_clip_val=1.0,
        precision='16-mixed' if torch.cuda.is_available() else 32,
        log_every_n_steps=10
    )
    
    # Train model
    print("Starting training...")
    trainer.fit(model, train_loader, val_loader)
    
    print(f"\nTraining complete!")
    print(f"Best model saved to: {checkpoint_callback.best_model_path}")
    print(f"Best validation accuracy: {checkpoint_callback.best_model_score:.4f}")


if __name__ == '__main__':
    main()
