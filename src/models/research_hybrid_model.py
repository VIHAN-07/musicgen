"""
Research-Grade Hybrid Music Generation Model
===========================================

This module implements a novel hybrid architecture combining LSTM and Transformer components
for advanced music generation. Key research contributions:

1. Multi-Scale Temporal Modeling: Combines LSTM's sequential processing with Transformer's 
   parallel attention for capturing both short-term and long-term musical dependencies
2. Hierarchical Attention: Implements both self-attention and cross-attention between LSTM 
   and Transformer representations
3. Musical Structure Awareness: Incorporates positional encoding specifically designed for 
   musical time signatures and bar structures
4. Style-Conditioned Generation: Allows conditioning on musical style embeddings
5. Adaptive Fusion Mechanism: Dynamically weights LSTM vs Transformer contributions

Author: Research Team
Date: 2025
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import math

@keras.utils.register_keras_serializable(package="musicgen")
class PositionalEncoding(layers.Layer):
    """
    Musical positional encoding that considers both temporal position and musical structure
    """
    def __init__(self, d_model, max_length=1000, phase_encoding=True, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.max_length = max_length
        self.phase_encoding = phase_encoding
        if d_model < 4 or d_model % 2: raise ValueError("d_model must be even and >=4")
        
    def build(self, input_shape):
        # Create positional encoding matrix
        pe = np.zeros((self.max_length, self.d_model))
        position = np.arange(0, self.max_length)[:, np.newaxis]
        
        # Standard sinusoidal encoding
        div_term = np.exp(np.arange(0, self.d_model, 2) * -(math.log(10000.0) / self.d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        # Musical structure encoding (4/4 time signature awareness)
        for i in range(self.max_length) if self.phase_encoding else []:
            beat_position = i % 4  # Position within a 4-beat measure
            pe[i, -4:] = [1 if j == beat_position else 0 for j in range(4)]
        
        self.pe = self.add_weight(
            name='positional_encoding',
            shape=(self.max_length, self.d_model),
            initializer='zeros',
            trainable=False
        )
        self.pe.assign(pe.astype(np.float32))
        
    def call(self, inputs):
        seq_len = tf.shape(inputs)[1]
        tf.debugging.assert_less_equal(seq_len, self.max_length)
        return inputs + tf.cast(self.pe[:seq_len, :], inputs.dtype)

@keras.utils.register_keras_serializable(package="musicgen")
class MultiHeadCrossAttention(layers.Layer):
    """
    Cross-attention mechanism between LSTM and Transformer representations
    """
    def __init__(self, d_model, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = d_model // num_heads
        
        self.wq = layers.Dense(d_model)
        self.wk = layers.Dense(d_model)
        self.wv = layers.Dense(d_model)
        self.dense = layers.Dense(d_model)
        
    def split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def call(self, query, key, value, attention_mask=None):
        batch_size = tf.shape(query)[0]
        
        q = self.split_heads(self.wq(query), batch_size)
        k = self.split_heads(self.wk(key), batch_size)
        v = self.split_heads(self.wv(value), batch_size)
        
        # Scaled dot-product attention
        matmul_qk = tf.matmul(q, k, transpose_b=True)
        dk = tf.cast(tf.shape(k)[-1], matmul_qk.dtype)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
        
        if attention_mask is not None:
            scaled_attention_logits = tf.where(tf.cast(attention_mask, tf.bool), tf.cast(-1e4, scaled_attention_logits.dtype), scaled_attention_logits)
        
        attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
        output = tf.matmul(attention_weights, v)
        
        output = tf.transpose(output, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(output, (batch_size, -1, self.d_model))
        
        return self.dense(concat_attention), attention_weights

@keras.utils.register_keras_serializable(package="musicgen")
class AdaptiveFusionLayer(layers.Layer):
    """
    Adaptive fusion mechanism that learns optimal combination of LSTM and Transformer features
    """
    def __init__(self, d_model, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.gate_network = keras.Sequential([
            layers.Dense(d_model // 2, activation='relu'),
            layers.Dense(d_model // 4, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        self.layer_norm = layers.LayerNormalization()
        
    def call(self, lstm_output, transformer_output):
        # Concatenate features for gate computation
        combined = tf.concat([lstm_output, transformer_output], axis=-1)
        
        # Compute adaptive gate
        gate = self.gate_network(combined)
        
        # Adaptive fusion
        fused = gate * lstm_output + (1 - gate) * transformer_output
        
        # Residual connection and normalization
        return self.layer_norm(fused + lstm_output + transformer_output)

@keras.utils.register_keras_serializable(package="musicgen")
class StyleConditioningLayer(layers.Layer):
    """
    Style conditioning mechanism for genre-aware music generation
    """
    def __init__(self, d_model, num_styles=5, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_styles = num_styles
        self.style_embedding = layers.Embedding(num_styles, d_model)
        self.style_projection = layers.Dense(d_model)
        
    def call(self, inputs, style_ids):
        # Get style embeddings
        style_emb = self.style_embedding(style_ids)
        style_proj = self.style_projection(style_emb)
        
        # Add style conditioning to inputs
        return inputs + tf.expand_dims(style_proj, 1)

@keras.utils.register_keras_serializable(package="musicgen")
class ResearchHybridMusicModel(keras.Model):
    """
    Novel Hybrid LSTM-Transformer Architecture for Music Generation
    
    This model combines the sequential processing capabilities of LSTMs with
    the parallel attention mechanisms of Transformers, specifically designed
    for music generation tasks.
    
    Key Features:
    - Multi-scale temporal modeling
    - Hierarchical attention mechanisms
    - Musical structure awareness
    - Style conditioning
    - Adaptive fusion of representations
    """
    
    def __init__(self, 
                 vocab_size,
                 d_model=256,
                 num_layers=4,
                 num_heads=8,
                 lstm_units=256,
                 dropout_rate=0.1,
                 max_length=1000,
                 num_styles=5,
                 architecture="hybrid",
                 phase_encoding=True,
                 use_cross_attention=True,
                 adaptive_fusion=True,
                 **kwargs):
        super().__init__(**kwargs)
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.lstm_units = lstm_units
        self.dropout_rate, self.max_length, self.num_styles = dropout_rate, max_length, num_styles
        self.architecture, self.phase_encoding = architecture, phase_encoding
        self.use_cross_attention, self.adaptive_fusion = use_cross_attention, adaptive_fusion
        if architecture not in {"hybrid", "lstm", "transformer"} or num_layers < 2 or num_layers % 2 or d_model % num_heads or max_length < 1:
            raise ValueError("invalid architecture configuration")
        
        # Input embedding and positional encoding
        self.embedding = layers.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_length, phase_encoding)
        self.dropout = layers.Dropout(dropout_rate)
        
        # Style conditioning
        self.style_conditioning = StyleConditioningLayer(d_model, num_styles) if num_styles > 0 else None
        
        # LSTM branch for sequential modeling
        self.lstm_layers = []
        for i in range(num_layers // 2 if architecture != "transformer" else 0):
            self.lstm_layers.append(
                layers.LSTM(lstm_units, return_sequences=True, dropout=dropout_rate)
            )
        
        # LSTM output projection to match transformer dimension
        self.lstm_projection = layers.Dense(d_model) if architecture != "transformer" else None
        
        # Transformer branch for attention-based modeling
        self.transformer_layers = []
        for i in range(num_layers // 2 if architecture != "lstm" else 0):
            self.transformer_layers.append(
                layers.MultiHeadAttention(num_heads, d_model // num_heads, dropout=dropout_rate)
            )
        
        # Cross-attention between LSTM and Transformer
        self.cross_attention = MultiHeadCrossAttention(d_model, num_heads) if architecture == "hybrid" and use_cross_attention else None
        
        # Adaptive fusion
        self.fusion_layer = AdaptiveFusionLayer(d_model) if architecture == "hybrid" and adaptive_fusion else None
        self.fixed_fusion_norm = layers.LayerNormalization() if architecture == "hybrid" and not adaptive_fusion else None
        
        # Output layers
        self.layer_norm = layers.LayerNormalization()
        self.final_dropout = layers.Dropout(dropout_rate)
        self.output_projection = layers.Dense(vocab_size)
        
        self.attention_norms = [layers.LayerNormalization() for _ in self.transformer_layers]
        self.ffn_norms = [layers.LayerNormalization() for _ in self.transformer_layers]

        # Feed-forward networks for transformer layers
        self.ffn_layers = []
        for i in range(len(self.transformer_layers)):
            self.ffn_layers.append(
                keras.Sequential([
                    layers.Dense(d_model * 4, activation='relu'),
                    layers.Dropout(dropout_rate),
                    layers.Dense(d_model)
                ])
            )
        
    def build(self, input_shape):
        length = input_shape[-1] or 1
        dummy = tf.zeros((1, length), dtype=tf.int32)
        if self.style_conditioning is not None:
            self.call(dummy, style_ids=tf.zeros((1,),dtype=tf.int32), training=False)
        else:
            self.call(dummy, training=False)
        super().build(input_shape)

    def create_padding_mask(self, seq):
        """Create padding mask for attention"""
        # Fixed-length unpadded MIDI-token windows: token 0 is a real pitch.
        return tf.zeros_like(seq[:, tf.newaxis, tf.newaxis, :], dtype=tf.float32)
    
    def create_look_ahead_mask(self, size):
        """Create look-ahead mask for autoregressive generation"""
        mask = 1 - tf.linalg.band_part(tf.ones((size, size)), -1, 0)
        return mask
    
    def call(self, inputs, style_ids=None, training=None, mask=None):
        seq_len = tf.shape(inputs)[1]
        
        # Input embedding and positional encoding
        x = self.embedding(inputs)
        x = x * tf.math.sqrt(tf.cast(self.d_model, x.dtype))
        x = self.pos_encoding(x)
        
        # Style conditioning
        if style_ids is not None:
            if self.style_conditioning is None: raise ValueError("style conditioning disabled")
            x = self.style_conditioning(x, style_ids)
        
        x = self.dropout(x, training=training)
        
        # Create attention masks
        padding_mask = self.create_padding_mask(inputs) if mask is None else mask
        look_ahead_mask = self.create_look_ahead_mask(seq_len)
        combined_mask = tf.maximum(padding_mask, look_ahead_mask)
        
        # LSTM branch
        lstm_output = x
        for lstm_layer in self.lstm_layers:
            lstm_output = lstm_layer(lstm_output, training=training)
        if self.lstm_projection is not None:
            lstm_output = self.lstm_projection(lstm_output)
        
        # Transformer branch
        transformer_output = x
        for i, (attn_layer, ffn_layer) in enumerate(zip(self.transformer_layers, self.ffn_layers)):
            # Self-attention
            attn_output = attn_layer(
                transformer_output, transformer_output,
                attention_mask=tf.equal(combined_mask[:, 0, :, :], 0),
                training=training
            )
            transformer_output = self.attention_norms[i](transformer_output + attn_output)
            
            # Feed-forward
            ffn_output = ffn_layer(transformer_output, training=training)
            transformer_output = self.ffn_norms[i](transformer_output + ffn_output)
        
        if self.architecture == "lstm":
            fused_output = lstm_output
        elif self.architecture == "transformer":
            fused_output = transformer_output
        else:
            parallel = transformer_output
            if self.cross_attention is not None:
                parallel, _ = self.cross_attention(lstm_output, transformer_output, transformer_output, attention_mask=combined_mask)
            fused_output = (self.fusion_layer(lstm_output, parallel) if self.fusion_layer is not None
                            else self.fixed_fusion_norm(1.5 * (lstm_output + parallel)))

        # Final processing
        output = self.layer_norm(fused_output)
        output = self.final_dropout(output, training=training)
        output = self.output_projection(output)
        
        return output
    
    def generate_music(self, 
                      seed_sequence, 
                      length=100, 
                      temperature=1.0, 
                      style_id=None,
                      top_k=40,
                      top_p=0.9,
                      seed=None):
        """
        Generate music using nucleus sampling with temperature control
        """
        if temperature <= 0 or not 0 < top_p <= 1 or top_k < 0 or length < 0:
            raise ValueError("invalid generation parameters")
        generated = tf.convert_to_tensor(seed_sequence, dtype=tf.int32)
        if generated.shape.rank != 2 or generated.shape[1] == 0:
            raise ValueError("seed_sequence must be a nonempty rank-2 tensor")
        
        for step in range(length):
            # Get predictions
            predictions = self(generated[:, -self.max_length:], style_ids=style_id, training=False)
            predictions = predictions[:, -1, :] / temperature
            
            # Apply top-k and top-p filtering
            if top_k > 0:
                top_k_indices = tf.nn.top_k(predictions, k=min(top_k, self.vocab_size)).indices
                top_k_mask = tf.reduce_sum(tf.one_hot(top_k_indices, self.vocab_size), axis=1)
                predictions = tf.where(top_k_mask == 1, predictions, -float('inf'))
            
            if top_p < 1.0:
                sorted_logits = tf.sort(predictions, direction='DESCENDING')
                sorted_indices = tf.argsort(predictions, direction='DESCENDING')
                cumulative_probs = tf.cumsum(tf.nn.softmax(sorted_logits), axis=-1)
                
                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove = tf.concat([
                    tf.zeros_like(sorted_indices_to_remove[:, :1]),
                    sorted_indices_to_remove[:, :-1]
                ], axis=-1)
                
                inverse_indices = tf.argsort(sorted_indices, axis=-1)
                indices_to_remove = tf.gather(sorted_indices_to_remove, inverse_indices, batch_dims=1)
                predictions = tf.where(indices_to_remove, -float('inf'), predictions)
            
            # Sample next token
            next_token = (tf.random.categorical(predictions, 1, dtype=tf.int32) if seed is None else
                          tf.random.stateless_categorical(predictions, 1, seed=[seed, step], dtype=tf.int32))
            generated = tf.concat([generated, next_token], axis=1)
        
        return generated
    
    def get_config(self):
        """Return model configuration for serialization"""
        config = super().get_config()
        config.update({
            'vocab_size': self.vocab_size,
            'd_model': self.d_model,
            'num_layers': self.num_layers,
            'num_heads': self.num_heads,
            'lstm_units': self.lstm_units,
            'dropout_rate': self.dropout_rate, 'max_length': self.max_length, 'num_styles': self.num_styles,
            'architecture': self.architecture, 'phase_encoding': self.phase_encoding,
            'use_cross_attention': self.use_cross_attention, 'adaptive_fusion': self.adaptive_fusion,
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        """Create model from configuration"""
        return cls(**config)

# Custom loss function for music generation
@keras.utils.register_keras_serializable(package="musicgen")
class MusicGenerationLoss(keras.losses.Loss):
    """Compatibility name for the verified token cross-entropy objective.

    The former argmax-based token jump penalty had zero gradient and did not
    represent pitch when IDs came from an arbitrary mapping. Do not use it.
    """
    def __init__(self, coherence_weight=0.0, **kwargs):
        super().__init__(**kwargs)
        if coherence_weight != 0:
            raise ValueError("pitch-coherence objective is not validated")
        self.coherence_weight = coherence_weight

    def call(self, y_true, y_pred):
        return keras.losses.sparse_categorical_crossentropy(y_true, y_pred, from_logits=True)

    def get_config(self):
        return {**super().get_config(), "coherence_weight": self.coherence_weight}

# Model builder function
def create_research_model(vocab_size, **kwargs):
    """
    Create and compile the research hybrid model
    """
    model = ResearchHybridMusicModel(vocab_size, **kwargs)
    
    # Custom optimizer with learning rate scheduling
    initial_learning_rate = 0.001
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate,
        decay_steps=1000,
        decay_rate=0.9,
        staircase=True
    )
    
    optimizer = keras.optimizers.Adam(learning_rate=lr_schedule, clipnorm=1.0)
    
    # Compile with custom loss
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name='accuracy'),
                 keras.metrics.SparseCategoricalCrossentropy(from_logits=True, name='token_crossentropy')]
    )
    
    return model

if __name__ == "__main__":
    # Example usage
    vocab_size = 128  # MIDI note range
    model = create_research_model(vocab_size)
    
    # Print model summary
    dummy_input = tf.random.uniform((1, 50), 0, vocab_size, dtype=tf.int32)
    dummy_style = tf.constant([0])
    output = model(dummy_input, style_ids=dummy_style)
    print(f"Model output shape: {output.shape}")
    print(f"Model parameters: {model.count_params():,}")