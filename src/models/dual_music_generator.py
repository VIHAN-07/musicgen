import numpy as np
import tensorflow as tf
from typing import List, Dict, Optional, Tuple
import os
import pickle
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DualMusicGenerator:
    """
    Manages both LSTM and Transformer models for music generation.
    Allows switching between models and unified generation interface.
    """
    
    def __init__(self, models_dir: str = None):
        if models_dir is None:
            # Try to find the models directory relative to this file
            current_dir = Path(__file__).parent
            project_root = current_dir.parent.parent
            self.models_dir = project_root / "models" / "saved_models"
        else:
            self.models_dir = Path(models_dir)
        
        self.lstm_model = None
        self.transformer_model = None
        self.note_to_int = {}
        self.int_to_note = {}
        self.vocab_size = 0
        self.sequence_length = 50
        self.transformer_sequence_length = 8  # Override for transformer
        self.current_model_type = "LSTM"
        
        self._load_mappings()
        self._load_models()
        
    def _load_mappings(self):
        """Load note mappings from the saved files."""
        try:
            # Try to load from note_mappings.npz first
            mappings_path = self.models_dir / "note_mappings.npz"
            if mappings_path.exists():
                data = np.load(mappings_path, allow_pickle=True)
                self.note_to_int = data['note_to_int'].item()
                self.int_to_note = data['int_to_note'].item()
                if 'sequence_length' in data:
                    self.sequence_length = int(data['sequence_length'])
                if 'transformer_sequence_length' in data:
                    self.transformer_sequence_length = int(data['transformer_sequence_length'])
                else:
                    # Override transformer sequence length even if mappings say 16
                    self.transformer_sequence_length = 8
                    logger.info(f"Enforced transformer_sequence_length = {self.transformer_sequence_length}")
                
                self.vocab_size = len(self.note_to_int)
                logger.info(f"Loaded mappings: vocab_size={self.vocab_size}, lstm_seq_len={self.sequence_length}, transformer_seq_len={self.transformer_sequence_length}")
                return
        except Exception as e:
            logger.warning(f"Failed to load note_mappings.npz: {e}")
        
        # Fallback: create basic mappings
        self._create_default_mappings()
    
    def _create_default_mappings(self):
        """Create default note mappings if none found."""
        notes = []
        for i in range(128):  # MIDI range
            notes.append(str(i))
        notes.append('REST')
        
        self.note_to_int = {note: i for i, note in enumerate(notes)}
        self.int_to_note = {i: note for i, note in enumerate(notes)}
        self.vocab_size = len(notes)
        logger.info(f"Created default mappings with {self.vocab_size} tokens")
    
    def _load_models(self):
        """Load both LSTM and Transformer models."""
        self._load_lstm_model()
        self._load_transformer_model()
    
    def _load_lstm_model(self):
        """Load LSTM model."""
        try:
            # Try different LSTM model files
            lstm_files = ["lstm_model.h5", "simple_model.h5", "latest_model.h5"]
            for filename in lstm_files:
                model_path = self.models_dir / filename
                if model_path.exists():
                    self.lstm_model = tf.keras.models.load_model(str(model_path))
                    logger.info(f"Loaded LSTM model: {filename}")
                    return
            logger.warning("No LSTM model found")
        except Exception as e:
            logger.error(f"Error loading LSTM model: {e}")
    
    def _load_transformer_model(self):
        """Load Transformer model."""
        try:
            # Try loading the new transformer model first
            new_transformer_files = ["transformer_model_new.keras"]
            for filename in new_transformer_files:
                model_path = self.models_dir / filename
                if model_path.exists():
                    try:
                        # Import the new transformer model classes
                        from .transformer_model import load_music_transformer
                        self.transformer_model = load_music_transformer(str(model_path))
                        if self.transformer_model is not None:
                            logger.info(f"Loaded new Transformer model: {filename}")
                            return
                    except Exception as e:
                        logger.warning(f"Failed to load new transformer {filename}: {e}")
                        continue
            
            # Fallback to old transformer loading logic
            # Custom objects for transformer layers
            custom_objects = {
                'PositionalEncoding': self._get_positional_encoding_class(),
                'TransformerBlock': self._get_transformer_block_class()
            }
            
            # Try transformer_native.keras, then fallback to .h5
            transformer_files = ["transformer_native.keras", "transformer_model.h5"]
            for filename in transformer_files:
                model_path = self.models_dir / filename
                if model_path.exists():
                    try:
                        with tf.keras.utils.custom_object_scope(custom_objects):
                            self.transformer_model = tf.keras.models.load_model(str(model_path))
                        logger.info(f"Loaded old Transformer model: {filename}")
                        return
                    except Exception as e:
                        logger.warning(f"Failed to load {filename}: {e}")
                        continue
            logger.warning("No Transformer model found")
        except Exception as e:
            logger.error(f"Error loading Transformer model: {e}")
    
    def _get_positional_encoding_class(self):
        """Get PositionalEncoding class for model loading."""
        class PositionalEncoding(tf.keras.layers.Layer):
            def __init__(self, max_len=1000, d_model=128, **kwargs):
                super().__init__(**kwargs)
                self.max_len = max_len
                self.d_model = d_model
                self.pos_encoding = self._create_positional_encoding()
            
            def _create_positional_encoding(self):
                pos = np.arange(self.max_len)[:, np.newaxis]
                div_term = np.exp(np.arange(0, self.d_model, 2) * -(np.log(10000.0) / self.d_model))
                
                pos_encoding = np.zeros((self.max_len, self.d_model))
                pos_encoding[:, 0::2] = np.sin(pos * div_term)
                pos_encoding[:, 1::2] = np.cos(pos * div_term)
                
                return tf.constant(pos_encoding[np.newaxis, :, :], dtype=tf.float32)
            
            def call(self, x):
                seq_len = tf.shape(x)[1]
                return x + self.pos_encoding[:, :seq_len, :]
            
            def get_config(self):
                config = super().get_config()
                config.update({
                    'max_len': self.max_len,
                    'd_model': self.d_model
                })
                return config
        
        return PositionalEncoding
    
    def _get_transformer_block_class(self):
        """Get TransformerBlock class for model loading."""
        class TransformerBlock(tf.keras.layers.Layer):
            def __init__(self, d_model=128, num_heads=8, ff_dim=512, dropout_rate=0.1, **kwargs):
                super().__init__(**kwargs)
                self.d_model = d_model
                self.num_heads = num_heads
                self.ff_dim = ff_dim
                self.dropout_rate = dropout_rate
                
                self.attention = tf.keras.layers.MultiHeadAttention(
                    num_heads=num_heads, key_dim=d_model // num_heads
                )
                self.ffn = tf.keras.Sequential([
                    tf.keras.layers.Dense(ff_dim, activation='relu'),
                    tf.keras.layers.Dense(d_model)
                ])
                self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
                self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
                self.dropout1 = tf.keras.layers.Dropout(dropout_rate)
                self.dropout2 = tf.keras.layers.Dropout(dropout_rate)
            
            def call(self, x, training=None):
                # Create causal mask for decoder
                seq_len = tf.shape(x)[1]
                causal_mask = tf.linalg.band_part(tf.ones((seq_len, seq_len)), -1, 0)
                causal_mask = tf.cast(causal_mask, tf.bool)
                
                attn_output = self.attention(x, x, attention_mask=causal_mask, training=training)
                attn_output = self.dropout1(attn_output, training=training)
                out1 = self.layernorm1(x + attn_output)
                
                ffn_output = self.ffn(out1)
                ffn_output = self.dropout2(ffn_output, training=training)
                return self.layernorm2(out1 + ffn_output)
            
            def get_config(self):
                config = super().get_config()
                config.update({
                    'd_model': self.d_model,
                    'num_heads': self.num_heads,
                    'ff_dim': self.ff_dim,
                    'dropout_rate': self.dropout_rate
                })
                return config
        
        return TransformerBlock
    
    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        available = []
        if self.lstm_model is not None:
            available.append("LSTM")
        if self.transformer_model is not None:
            available.append("Transformer")
        return available
    
    def switch_model(self, model_type: str):
        """Switch active model."""
        available_models = self.get_available_models()
        if model_type not in available_models:
            raise ValueError(f"Model {model_type} not available. Available: {available_models}")
        
        self.current_model_type = model_type
        logger.info(f"Switched to {model_type} model")
    
    def get_current_model(self) -> str:
        """Get current active model type."""
        return self.current_model_type
    
    def generate_sequence(self, length: int = 16, temperature: float = 1.0, 
                         seed: Optional[List[str]] = None) -> List[str]:
        """
        Generate a music sequence using the active model.
        
        Args:
            length: Number of notes to generate
            temperature: Sampling temperature (higher = more random)
            seed: Optional seed sequence
            
        Returns:
            Generated sequence as list of note strings
        """
        if self.current_model_type == "LSTM":
            return self._generate_lstm(length, temperature, seed)
        elif self.current_model_type == "Transformer":
            return self._generate_transformer(length, temperature, seed)
        else:
            raise ValueError(f"Unknown model type: {self.current_model_type}")
    
    def _generate_lstm(self, length: int, temperature: float, seed: Optional[List[str]]) -> List[str]:
        """Generate using LSTM model."""
        if self.lstm_model is None:
            raise ValueError("LSTM model not loaded")
        
        # Prepare seed
        if seed is None:
            seed = self._get_random_seed(self.sequence_length)
        
        # Convert to integers
        seed_ints = self._notes_to_ints(seed[-self.sequence_length:])
        while len(seed_ints) < self.sequence_length:
            seed_ints.insert(0, self.note_to_int.get('REST', 0))
        
        generated = seed_ints.copy()
        
        for _ in range(length):
            input_seq = np.array([generated[-self.sequence_length:]])
            predictions = self.lstm_model.predict(input_seq, verbose=0)[0]
            
            # Apply temperature
            predictions = np.log(predictions + 1e-8) / temperature
            predictions = tf.nn.softmax(predictions).numpy()
            
            # Sample next note
            next_note = np.random.choice(len(predictions), p=predictions)
            generated.append(next_note)
        
        # Convert back to notes
        return self._ints_to_notes(generated[-length:])
    
    def _generate_transformer(self, length: int, temperature: float, seed: Optional[List[str]]) -> List[str]:
        """Generate using Transformer model."""
        if self.transformer_model is None:
            raise ValueError("Transformer model not loaded")
        
        # Check if this is the new transformer model type
        is_new_transformer = hasattr(self.transformer_model, '__class__') and \
                           self.transformer_model.__class__.__name__ == 'MusicTransformer'
        
        if is_new_transformer:
            # Use sequence length of 4 for new transformer
            seq_len = 4
        else:
            # Use transformer sequence length for old models
            seq_len = self.transformer_sequence_length
        
        # Prepare seed
        if seed is None:
            seed = self._get_random_seed(seq_len)
        
        # Convert to integers and ensure proper length
        seed_ints = self._notes_to_ints(seed[-seq_len:])
        while len(seed_ints) < seq_len:
            seed_ints.insert(0, self.note_to_int.get('REST', 0))
        
        generated = seed_ints.copy()
        
        for _ in range(length):
            input_seq = np.array([generated[-seq_len:]])
            predictions = self.transformer_model.predict(input_seq, verbose=0)
            
            if is_new_transformer:
                # New transformer outputs (batch_size, vocab_size)
                if len(predictions.shape) == 2:
                    predictions = predictions[0]  # Take first batch item
                else:
                    predictions = predictions.flatten()
            else:
                # Old transformer handling
                if len(predictions.shape) == 3:
                    predictions = predictions[0, -1, :]  # Take last timestep
                elif len(predictions.shape) == 2:
                    predictions = predictions[0, :]  # Take first batch item
                else:
                    predictions = predictions.flatten()
            
            # Ensure we have the right vocab size
            if len(predictions) != self.vocab_size:
                logger.warning(f"Prediction size {len(predictions)} != vocab_size {self.vocab_size}")
                # Take first vocab_size elements or pad with zeros
                if len(predictions) > self.vocab_size:
                    predictions = predictions[:self.vocab_size]
                else:
                    padded = np.zeros(self.vocab_size)
                    padded[:len(predictions)] = predictions
                    predictions = padded
            
            # Apply temperature
            predictions = np.log(predictions + 1e-8) / temperature
            predictions = tf.nn.softmax(predictions).numpy()
            
            # Sample next note
            try:
                next_note = np.random.choice(len(predictions), p=predictions)
            except:
                # Fallback to most likely
                next_note = np.argmax(predictions)
            
            generated.append(next_note)
        
        # Convert back to notes
        return self._ints_to_notes(generated[-length:])
    
    def _get_random_seed(self, length: int) -> List[str]:
        """Generate a random seed sequence."""
        notes = ['60', '62', '64', '65', '67', '69', '71', 'REST']  # C major scale + rest
        return [np.random.choice(notes) for _ in range(length)]
    
    def _notes_to_ints(self, notes: List[str]) -> List[int]:
        """Convert note strings to integers."""
        return [self.note_to_int.get(note, self.note_to_int.get('REST', 0)) for note in notes]
    
    def _ints_to_notes(self, ints: List[int]) -> List[str]:
        """Convert integers to note strings."""
        return [self.int_to_note.get(i, 'REST') for i in ints]


def get_music_generator() -> DualMusicGenerator:
    """Get a singleton instance of the music generator."""
    if not hasattr(get_music_generator, '_instance'):
        get_music_generator._instance = DualMusicGenerator()
    return get_music_generator._instance