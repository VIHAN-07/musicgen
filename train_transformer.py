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
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.models.transformer_model import MusicTransformer, create_music_transformer, save_music_transformer
from config import Config

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TransformerTrainer:
    """Trainer class for Transformer music generation model."""
    
    def __init__(self, config: Config):
        self.config = config
        self.models_dir = Path(config.MODELS_DIR)
        self.data_dir = Path(config.DATA_DIR) / "processed"
        
        # Model parameters
        self.sequence_length = 64  # Longer sequences for transformer
        self.embed_dim = 128
        self.num_layers = 4
        self.num_heads = 8
        self.ff_dim = 512
        self.dropout_rate = 0.1
        
        # Training parameters
        self.batch_size = 32
        self.epochs = 100
        self.learning_rate = 0.001
        self.patience = 15
        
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
        
        # Create training data for transformer (longer sequences)
        X, y = self._create_sequences(sequences)
        logger.info(f"Created training data: X={X.shape}, y={y.shape}")
        
        return X, y
    
    def _create_sequences(self, sequences: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create input-output sequence pairs for training."""
        X = []
        y = []
        
        for sequence in sequences:
            if len(sequence) >= self.sequence_length + 1:
                for i in range(len(sequence) - self.sequence_length):
                    X.append(sequence[i:i + self.sequence_length])
                    y.append(sequence[i + 1:i + self.sequence_length + 1])
        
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
        return history\n    \n    def save_model(self, model_name: str = \"transformer_model_new.keras\") -> bool:\n        \"\"\"Save the trained model.\"\"\"\n        if self.model is None:\n            logger.error(\"No model to save\")\n            return False\n        \n        model_path = self.models_dir / model_name\n        success = save_music_transformer(self.model, str(model_path))\n        \n        if success:\n            # Also save model metadata\n            metadata = {\n                'vocab_size': self.vocab_size,\n                'sequence_length': self.sequence_length,\n                'embed_dim': self.embed_dim,\n                'num_layers': self.num_layers,\n                'num_heads': self.num_heads,\n                'ff_dim': self.ff_dim,\n                'dropout_rate': self.dropout_rate,\n                'note_to_int': self.note_to_int,\n                'int_to_note': self.int_to_note,\n                'training_date': datetime.now().isoformat()\n            }\n            \n            metadata_path = self.models_dir / f\"{model_name}_metadata.pkl\"\n            with open(metadata_path, 'wb') as f:\n                pickle.dump(metadata, f)\n            \n            logger.info(f\"Model and metadata saved to {model_path}\")\n        \n        return success\n    \n    def generate_sample(self, length: int = 16, temperature: float = 1.0) -> None:\n        \"\"\"Generate a sample sequence to test the model.\"\"\"\n        if self.model is None:\n            logger.error(\"No model loaded\")\n            return\n        \n        logger.info(f\"Generating sample sequence of length {length}...\")\n        \n        # Start with a random seed\n        seed = np.random.randint(0, self.vocab_size, size=(1, self.sequence_length))\n        generated = seed[0].tolist()\n        \n        for _ in range(length):\n            # Prepare input\n            input_seq = np.array([generated[-self.sequence_length:]])\n            \n            # Predict next note\n            predictions = self.model(input_seq)[0, -1, :]\n            \n            # Apply temperature\n            predictions = tf.nn.log_softmax(predictions / temperature)\n            predictions = tf.nn.softmax(predictions)\n            \n            # Sample next note\n            next_note = tf.random.categorical(predictions[None, :], 1)[0, 0].numpy()\n            generated.append(int(next_note))\n        \n        # Convert to note names\n        note_sequence = [self.int_to_note.get(i, 'REST') for i in generated[-length:]]\n        logger.info(f\"Generated sequence: {note_sequence}\")\n\n\ndef main():\n    \"\"\"Main training function.\"\"\"\n    parser = argparse.ArgumentParser(description='Train Transformer model for music generation')\n    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')\n    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')\n    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')\n    parser.add_argument('--sequence-length', type=int, default=64, help='Sequence length')\n    parser.add_argument('--embed-dim', type=int, default=128, help='Embedding dimension')\n    parser.add_argument('--num-layers', type=int, default=4, help='Number of transformer layers')\n    parser.add_argument('--num-heads', type=int, default=8, help='Number of attention heads')\n    parser.add_argument('--save-name', type=str, default='transformer_model_new.keras', help='Model save name')\n    \n    args = parser.parse_args()\n    \n    # Load config\n    config = Config()\n    \n    # Create trainer\n    trainer = TransformerTrainer(config)\n    trainer.epochs = args.epochs\n    trainer.batch_size = args.batch_size\n    trainer.learning_rate = args.learning_rate\n    trainer.sequence_length = args.sequence_length\n    trainer.embed_dim = args.embed_dim\n    trainer.num_layers = args.num_layers\n    trainer.num_heads = args.num_heads\n    \n    try:\n        # Load data\n        X, y = trainer.load_data()\n        \n        # Create model\n        model = trainer.create_model()\n        \n        # Train model\n        history = trainer.train(X, y)\n        \n        # Save model\n        success = trainer.save_model(args.save_name)\n        \n        if success:\n            # Generate a sample\n            trainer.generate_sample()\n            \n            print(\"\\n🎵 Transformer training completed successfully! 🎵\")\n            print(f\"Model saved as: {args.save_name}\")\n            print(f\"Final training loss: {history.history['loss'][-1]:.4f}\")\n            print(f\"Final validation loss: {history.history['val_loss'][-1]:.4f}\")\n        else:\n            print(\"❌ Failed to save model\")\n            \n    except Exception as e:\n        logger.error(f\"Training failed: {e}\")\n        raise\n\n\nif __name__ == \"__main__\":\n    main()\n