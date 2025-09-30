"""
Transformer Model Training Script
=================================

This script trains a Transformer model for music generation using the processed MIDI data.
It loads the existing dataset, creates a Transformer model, and trains it with proper
validation and checkpointing.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
import logging
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import argparse
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.models.transformer_model import MusicTransformer, create_music_transformer, save_music_transformer
import config

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TransformerTrainer:
    """Trainer class for Transformer music generation model."""
    
    def __init__(self):
        self.models_dir = Path(config.MODELS_DIR)
        self.data_dir = Path(config.PROCESSED_DIR)
        
        # Model parameters
        self.sequence_length = 4  # Use the existing data sequence length
        self.embed_dim = 32       # Smaller model for small dataset
        self.num_layers = 1       # Single layer
        self.num_heads = 2        # Fewer heads
        self.ff_dim = 64          # Smaller FF dimension
        self.dropout_rate = 0.1
        
        # Training parameters
        self.batch_size = 1       # Small batch for tiny dataset
        self.epochs = 20
        self.learning_rate = 0.001
        self.patience = 10
        
        self.model = None
        self.vocab_size = None
        self.note_to_int = None
        self.int_to_note = None
        
    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load and prepare the training data."""
        logger.info("Loading processed data...")
        
        # Load note mappings
        mappings_file = self.data_dir / "note_mappings.pkl"
        if not mappings_file.exists():
            raise FileNotFoundError(f"Note mappings not found at {mappings_file}")
        
        with open(mappings_file, 'rb') as f:
            mappings = pickle.load(f)
            self.note_to_int = mappings['note_to_int']
            self.int_to_note = mappings['int_to_note']
            self.vocab_size = len(self.note_to_int)
        
        logger.info(f"Loaded mappings: vocab_size={self.vocab_size}")
        
        # Load processed sequences
        sequences_file = self.data_dir / "sequences.npy"
        if not sequences_file.exists():
            raise FileNotFoundError(f"Sequences not found at {sequences_file}")
        
        sequences = np.load(sequences_file)
        logger.info(f"Loaded sequences: shape={sequences.shape}")
        
        # Create training data for transformer
        X, y = self._create_sequences(sequences)
        logger.info(f"Created training data: X={X.shape}, y={y.shape}")
        
        return X, y
    
    def _create_sequences(self, sequences: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create input-output sequence pairs for training."""
        X = []
        y = []
        
        # For the small dataset, just take each sequence and predict the next note
        for sequence in sequences:
            if len(sequence) >= 2:  # Need at least 2 notes
                # Take sequence of length-1 as input, last note as target
                input_seq = sequence[:-1]
                target = sequence[-1]
                
                # Pad input to match sequence_length if needed
                if len(input_seq) < self.sequence_length:
                    padding = [0] * (self.sequence_length - len(input_seq))
                    input_seq = padding + input_seq.tolist()
                elif len(input_seq) > self.sequence_length:
                    input_seq = input_seq[-self.sequence_length:]
                else:
                    input_seq = input_seq.tolist()
                
                X.append(input_seq)
                y.append(target)
        
        return np.array(X), np.array(y)
    
    def create_model(self) -> MusicTransformer:
        """Create and compile the transformer model."""
        logger.info("Creating transformer model...")
        
        self.model = create_music_transformer(
            vocab_size=self.vocab_size,
            sequence_length=self.sequence_length,
            embed_dim=self.embed_dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            ff_dim=self.ff_dim,
            dropout_rate=self.dropout_rate
        )
        
        # Build the model by calling it with dummy data
        dummy_input = tf.random.uniform(
            (1, self.sequence_length), 
            maxval=self.vocab_size, 
            dtype=tf.int32
        )
        _ = self.model(dummy_input)
        
        logger.info(f"Model created with {self.model.count_params():,} parameters")
        return self.model
    
    def train(self, X: np.ndarray, y: np.ndarray) -> keras.callbacks.History:
        """Train the transformer model."""
        logger.info("Starting training...")
        
        # Split data
        split_idx = int(0.8 * len(X))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        logger.info(f"Training set: {X_train.shape[0]} sequences")
        logger.info(f"Validation set: {X_val.shape[0]} sequences")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.patience,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(self.models_dir / "transformer_checkpoint.keras"),
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False
            )
        ]
        
        # Train the model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=self.batch_size,
            epochs=self.epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Training completed!")
        return history
    
    def save_model(self, model_name: str = "transformer_model_new.keras") -> bool:
        """Save the trained model."""
        if self.model is None:
            logger.error("No model to save")
            return False
        
        model_path = self.models_dir / model_name
        success = save_music_transformer(self.model, str(model_path))
        
        if success:
            # Also save model metadata
            metadata = {
                'vocab_size': self.vocab_size,
                'sequence_length': self.sequence_length,
                'embed_dim': self.embed_dim,
                'num_layers': self.num_layers,
                'num_heads': self.num_heads,
                'ff_dim': self.ff_dim,
                'dropout_rate': self.dropout_rate,
                'note_to_int': self.note_to_int,
                'int_to_note': self.int_to_note,
                'training_date': datetime.now().isoformat()
            }
            
            metadata_path = self.models_dir / f"{model_name}_metadata.pkl"
            with open(metadata_path, 'wb') as f:
                pickle.dump(metadata, f)
            
            logger.info(f"Model and metadata saved to {model_path}")
        
        return success
    
    def generate_sample(self, length: int = 16, temperature: float = 1.0) -> None:
        """Generate a sample sequence to test the model."""
        if self.model is None:
            logger.error("No model loaded")
            return
        
        logger.info(f"Generating sample sequence of length {length}...")
        
        # Start with a random seed
        seed = np.random.randint(0, self.vocab_size, size=(1, self.sequence_length))
        generated = seed[0].tolist()
        
        for _ in range(length):
            # Prepare input
            input_seq = np.array([generated[-self.sequence_length:]])
            
            # Predict next note - model now outputs (batch_size, vocab_size)
            predictions = self.model(input_seq)  # Shape: (1, vocab_size)
            predictions = predictions[0]  # Shape: (vocab_size,)
            
            # Apply temperature
            predictions = tf.nn.log_softmax(predictions / temperature)
            predictions = tf.nn.softmax(predictions)
            
            # Sample next note
            next_note = tf.random.categorical(predictions[None, :], 1)[0, 0].numpy()
            generated.append(int(next_note))
        
        # Convert to note names
        note_sequence = [self.int_to_note.get(i, 'REST') for i in generated[-length:]]
        logger.info(f"Generated sequence: {note_sequence}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Transformer model for music generation')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--sequence-length', type=int, default=16, help='Sequence length')
    parser.add_argument('--embed-dim', type=int, default=64, help='Embedding dimension')
    parser.add_argument('--num-layers', type=int, default=2, help='Number of transformer layers')
    parser.add_argument('--num-heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--save-name', type=str, default='transformer_model_new.keras', help='Model save name')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = TransformerTrainer()
    trainer.epochs = args.epochs
    trainer.batch_size = args.batch_size
    trainer.learning_rate = args.learning_rate
    trainer.sequence_length = args.sequence_length
    trainer.embed_dim = args.embed_dim
    trainer.num_layers = args.num_layers
    trainer.num_heads = args.num_heads
    
    try:
        # Load data
        X, y = trainer.load_data()
        
        # Create model
        model = trainer.create_model()
        
        # Train model
        history = trainer.train(X, y)
        
        # Save model
        success = trainer.save_model(args.save_name)
        
        if success:
            # Generate a sample
            trainer.generate_sample()
            
            print("\\n🎵 Transformer training completed successfully! 🎵")
            print(f"Model saved as: {args.save_name}")
            print(f"Final training loss: {history.history['loss'][-1]:.4f}")
            print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
        else:
            print("❌ Failed to save model")
            
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()