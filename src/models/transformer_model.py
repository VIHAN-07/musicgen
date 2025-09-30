"""
Transformer Model for Music Generation
=====================================

This module implements a Transformer-based model for music generation.
The model uses attention mechanisms to learn musical patterns and generate 
coherent musical sequences.

Architecture:
- Input embedding layer for note tokens  
- Positional encoding for sequence position information
- Multiple transformer decoder blocks with causal attention
- Output dense layer for note prediction
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


@keras.utils.register_keras_serializable(package="musicgn")
class PositionalEncoding(layers.Layer):
    """
    Positional encoding layer for transformer architecture.
    
    Adds positional information to input embeddings using sinusoidal patterns.
    This allows the model to understand the relative positions of notes in sequences.
    """
    
    def __init__(self, max_length=1000, embed_dim=128, **kwargs):
        super().__init__(**kwargs)
        self.max_length = max_length
        self.embed_dim = embed_dim
        
    def build(self, input_shape):
        """Build the positional encoding matrix."""
        super().build(input_shape)
        
        # Create positional encoding matrix
        pos = np.arange(self.max_length)[:, np.newaxis]
        div_term = np.exp(np.arange(0, self.embed_dim, 2) * -(np.log(10000.0) / self.embed_dim))
        
        pos_encoding = np.zeros((self.max_length, self.embed_dim))
        pos_encoding[:, 0::2] = np.sin(pos * div_term)
        pos_encoding[:, 1::2] = np.cos(pos * div_term[:self.embed_dim//2])
        
        self.pos_encoding = self.add_weight(
            name="pos_encoding",
            shape=(1, self.max_length, self.embed_dim),
            initializer="zeros",
            trainable=False
        )
        self.pos_encoding.assign(tf.constant(pos_encoding[np.newaxis, :, :], dtype=tf.float32))
    
    def call(self, x):
        """Apply positional encoding to input."""
        seq_len = tf.shape(x)[1]
        return x + self.pos_encoding[:, :seq_len, :]
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "max_length": self.max_length,
            "embed_dim": self.embed_dim
        })
        return config


@keras.utils.register_keras_serializable(package="musicgn")
class TransformerBlock(layers.Layer):
    """
    Single transformer decoder block with causal attention.
    
    Implements the core transformer architecture with:
    - Multi-head causal self-attention
    - Feed-forward network
    - Residual connections and layer normalization
    """
    
    def __init__(self, embed_dim=128, num_heads=8, ff_dim=512, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        # Multi-head attention
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads, 
            key_dim=embed_dim // num_heads,
            dropout=dropout_rate
        )
        
        # Feed-forward network
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim)
        ])
        
        # Normalization and dropout
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
    
    def call(self, x, training=None):
        """Forward pass through transformer block."""
        # Create causal mask for autoregressive generation
        seq_len = tf.shape(x)[1]
        causal_mask = tf.linalg.band_part(tf.ones((seq_len, seq_len)), -1, 0)
        causal_mask = tf.cast(causal_mask, tf.bool)
        
        # Self-attention with causal mask
        attn_output = self.attention(
            x, x, 
            attention_mask=causal_mask, 
            training=training
        )
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        
        # Feed-forward network
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate
        })
        return config


@keras.utils.register_keras_serializable(package="musicgn")
class MusicTransformer(keras.Model):
    """
    Complete Transformer model for music generation.
    
    This model learns to predict the next note in a musical sequence
    using transformer architecture with causal attention.
    """
    
    def __init__(self, 
                 vocab_size: int,
                 sequence_length: int = 64,
                 embed_dim: int = 128,
                 num_layers: int = 4,
                 num_heads: int = 8,
                 ff_dim: int = 512,
                 dropout_rate: float = 0.1,
                 **kwargs):
        super().__init__(**kwargs)
        
        self.vocab_size = vocab_size
        self.sequence_length = sequence_length
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        # Input layers
        self.embedding = layers.Embedding(vocab_size, embed_dim)
        self.pos_encoding = PositionalEncoding(sequence_length, embed_dim)
        self.dropout = layers.Dropout(dropout_rate)
        
        # Transformer blocks
        self.transformer_blocks = [
            TransformerBlock(embed_dim, num_heads, ff_dim, dropout_rate)
            for _ in range(num_layers)
        ]
        
        # Output layer
        self.final_layer = layers.Dense(vocab_size)
    
    def call(self, x, training=None):
        """Forward pass through the transformer model."""
        # Input embedding and positional encoding
        x = self.embedding(x)
        x = self.pos_encoding(x)
        x = self.dropout(x, training=training)
        
        # Pass through transformer blocks
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, training=training)
        
        # Take only the last timestep for next note prediction
        x = x[:, -1, :]  # Shape: (batch_size, embed_dim)
        
        # Output projection
        return self.final_layer(x)  # Shape: (batch_size, vocab_size)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "vocab_size": self.vocab_size,
            "sequence_length": self.sequence_length,
            "embed_dim": self.embed_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate
        })
        return config


def create_music_transformer(vocab_size: int, 
                           sequence_length: int = 64,
                           embed_dim: int = 128,
                           num_layers: int = 4,
                           num_heads: int = 8,
                           ff_dim: int = 512,
                           dropout_rate: float = 0.1) -> MusicTransformer:
    """
    Create and compile a music transformer model.
    
    Args:
        vocab_size: Size of the vocabulary (number of unique notes)
        sequence_length: Length of input sequences
        embed_dim: Embedding dimension
        num_layers: Number of transformer layers
        num_heads: Number of attention heads
        ff_dim: Feed-forward dimension
        dropout_rate: Dropout rate for regularization
        
    Returns:
        Compiled MusicTransformer model
    """
    model = MusicTransformer(
        vocab_size=vocab_size,
        sequence_length=sequence_length,
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        ff_dim=ff_dim,
        dropout_rate=dropout_rate
    )
    
    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    
    return model


def load_music_transformer(model_path: str) -> Optional[MusicTransformer]:
    """
    Load a saved music transformer model.
    
    Args:
        model_path: Path to the saved model
        
    Returns:
        Loaded MusicTransformer model or None if loading fails
    """
    try:
        # Custom objects for loading
        custom_objects = {
            'MusicTransformer': MusicTransformer,
            'TransformerBlock': TransformerBlock,
            'PositionalEncoding': PositionalEncoding
        }
        
        with keras.utils.custom_object_scope(custom_objects):
            model = keras.models.load_model(model_path)
            logger.info(f"Successfully loaded transformer model from {model_path}")
            return model
            
    except Exception as e:
        logger.error(f"Failed to load transformer model: {e}")
        return None


def save_music_transformer(model: MusicTransformer, model_path: str) -> bool:
    """
    Save a music transformer model.
    
    Args:
        model: MusicTransformer model to save
        model_path: Path where to save the model
        
    Returns:
        True if successful, False otherwise
    """
    try:
        model.save(model_path)
        logger.info(f"Successfully saved transformer model to {model_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to save transformer model: {e}")
        return False


if __name__ == "__main__":
    # Test the transformer model
    print("🎵 Testing Music Transformer Model 🎵")
    
    # Create a test model
    vocab_size = 10
    sequence_length = 16
    batch_size = 4
    
    model = create_music_transformer(
        vocab_size=vocab_size,
        sequence_length=sequence_length,
        embed_dim=64,
        num_layers=2,
        num_heads=4,
        ff_dim=256
    )
    
    # Test with dummy data
    dummy_input = tf.random.uniform(
        (batch_size, sequence_length), 
        maxval=vocab_size, 
        dtype=tf.int32
    )
    
    print(f"Input shape: {dummy_input.shape}")
    
    # Forward pass
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, {sequence_length}, {vocab_size})")
    
    # Test serialization
    config = model.get_config()
    print(f"Model config keys: {list(config.keys())}")
    
    print("✅ Transformer model test completed successfully!")