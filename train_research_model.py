"""
Research Model Training Pipeline
===============================

Advanced training script for the hybrid LSTM-Transformer music generation model.
Includes comprehensive evaluation metrics, learning rate scheduling, early stopping,
and research-grade monitoring.

Author: Research Team
Date: 2025
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import pickle
import json
from datetime import datetime
import argparse
from typing import Dict, List, Tuple, Optional

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.research_hybrid_model import ResearchHybridMusicModel, create_research_model, MusicGenerationLoss
from preprocessing.data_loader import load_sequences
from utils.music_utils import sequences_to_midi

class ResearchMetrics:
    """
    Comprehensive metrics for research evaluation
    """
    
    @staticmethod
    def calculate_perplexity(model, test_data, batch_size=32):
        """Calculate perplexity on test data"""
        total_loss = 0
        total_tokens = 0
        
        for i in range(0, len(test_data), batch_size):
            batch = test_data[i:i+batch_size]
            if len(batch) < 2:
                continue
                
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            
            predictions = model(inputs, training=False)
            loss = keras.losses.sparse_categorical_crossentropy(
                targets, predictions, from_logits=True
            )
            
            total_loss += tf.reduce_sum(loss)
            total_tokens += tf.size(targets)
        
        avg_loss = total_loss / tf.cast(total_tokens, tf.float32)
        perplexity = tf.exp(avg_loss)
        
        return perplexity.numpy()
    
    @staticmethod
    def calculate_musical_coherence(sequences, vocab_size=128):
        """
        Calculate musical coherence metrics:
        - Pitch consistency (penalize large jumps)
        - Rhythmic regularity
        - Harmonic stability
        """
        coherence_scores = []
        
        for seq in sequences:
            if len(seq) < 10:
                continue
                
            # Pitch consistency (penalize jumps > octave)
            pitch_diffs = np.abs(np.diff(seq))
            large_jumps = np.sum(pitch_diffs > 12) / len(pitch_diffs)
            pitch_score = 1.0 - min(large_jumps, 1.0)
            
            # Rhythmic regularity (check for patterns)
            note_intervals = np.diff(seq)
            unique_intervals = len(np.unique(note_intervals))
            rhythm_score = 1.0 - min(unique_intervals / len(note_intervals), 1.0)
            
            # Harmonic stability (preference for scale notes)
            # Assume C major scale for simplicity
            c_major_notes = [0, 2, 4, 5, 7, 9, 11]  # C, D, E, F, G, A, B
            scale_notes = np.sum([note % 12 in c_major_notes for note in seq])
            harmony_score = scale_notes / len(seq)
            
            # Combined coherence score
            coherence = (pitch_score + rhythm_score + harmony_score) / 3
            coherence_scores.append(coherence)
        
        return np.mean(coherence_scores)
    
    @staticmethod
    def calculate_diversity_metrics(sequences):
        """
        Calculate diversity metrics:
        - Note range
        - Unique note count
        - Sequence uniqueness
        """
        all_notes = np.concatenate(sequences)
        
        # Note range
        note_range = np.max(all_notes) - np.min(all_notes)
        
        # Unique notes
        unique_notes = len(np.unique(all_notes))
        
        # Sequence uniqueness
        unique_sequences = len(set(tuple(seq) for seq in sequences))
        sequence_diversity = unique_sequences / len(sequences)
        
        return {
            'note_range': note_range,
            'unique_notes': unique_notes,
            'sequence_diversity': sequence_diversity
        }

class ResearchTrainer:
    """
    Research-grade training pipeline with comprehensive monitoring
    """
    
    def __init__(self, 
                 model_config: Dict,
                 training_config: Dict,
                 data_config: Dict):
        self.model_config = model_config
        self.training_config = training_config
        self.data_config = data_config
        
        # Initialize model
        self.model = create_research_model(**model_config)
        
        # Training history
        self.history = {
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'perplexity': [],
            'coherence': [],
            'diversity': []
        }
        
        # Setup directories
        self.setup_directories()
        
    def setup_directories(self):
        """Setup training directories"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = f"experiments/research_model_{timestamp}"
        
        os.makedirs(self.experiment_dir, exist_ok=True)
        os.makedirs(f"{self.experiment_dir}/checkpoints", exist_ok=True)
        os.makedirs(f"{self.experiment_dir}/samples", exist_ok=True)
        os.makedirs(f"{self.experiment_dir}/plots", exist_ok=True)
        
        # Save configuration
        with open(f"{self.experiment_dir}/config.json", 'w') as f:
            json.dump({
                'model_config': self.model_config,
                'training_config': self.training_config,
                'data_config': self.data_config
            }, f, indent=2)
    
    def load_data(self):
        """Load and prepare training data"""
        print("Loading training data...")
        
        # Load sequences
        data_path = self.data_config.get('data_path', 'data/processed/sequences.npy')
        if os.path.exists(data_path):
            sequences = np.load(data_path, allow_pickle=True)
        else:
            # Fallback to data loader
            sequences, _ = load_sequences(self.data_config.get('midi_dir', 'data/midi_files'))
        
        # Prepare training data
        sequence_length = self.training_config.get('sequence_length', 50)
        
        X, y = [], []
        for seq in sequences:
            if len(seq) < sequence_length + 1:
                continue
            for i in range(len(seq) - sequence_length):
                X.append(seq[i:i + sequence_length])
                y.append(seq[i + 1:i + sequence_length + 1])
        
        X = np.array(X)
        y = np.array(y)
        
        # Train/validation split
        split_idx = int(0.8 * len(X))
        
        self.X_train = X[:split_idx]
        self.y_train = y[:split_idx]
        self.X_val = X[split_idx:]
        self.y_val = y[split_idx:]
        
        print(f"Training samples: {len(self.X_train)}")
        print(f"Validation samples: {len(self.X_val)}")
        
        return self.X_train, self.y_train, self.X_val, self.y_val
    
    def create_callbacks(self):
        """Create training callbacks"""
        callbacks = []
        
        # Model checkpointing
        checkpoint_callback = keras.callbacks.ModelCheckpoint(
            filepath=f"{self.experiment_dir}/checkpoints/model_{{epoch:02d}}_{{val_loss:.4f}}.keras",
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            mode='min',
            verbose=1
        )
        callbacks.append(checkpoint_callback)
        
        # Early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=self.training_config.get('early_stopping_patience', 10),
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Learning rate reduction
        lr_reducer = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
        callbacks.append(lr_reducer)
        
        # CSV logging
        csv_logger = keras.callbacks.CSVLogger(
            f"{self.experiment_dir}/training_log.csv"
        )
        callbacks.append(csv_logger)
        
        # Custom callback for research metrics
        class ResearchMetricsCallback(keras.callbacks.Callback):
            def __init__(self, trainer):
                super().__init__()
                self.trainer = trainer
            
            def on_epoch_end(self, epoch, logs=None):
                if epoch % 5 == 0:  # Calculate every 5 epochs
                    self.trainer.calculate_research_metrics(epoch)
        
        callbacks.append(ResearchMetricsCallback(self))
        
        return callbacks
    
    def calculate_research_metrics(self, epoch):
        """Calculate and log research metrics"""
        print(f"\nCalculating research metrics for epoch {epoch}...")
        
        # Generate samples for evaluation
        seed_sequence = self.X_val[:5]  # Use first 5 validation sequences as seeds
        generated_sequences = []
        
        for seed in seed_sequence:
            generated = self.model.generate_music(
                tf.expand_dims(seed[:10], 0),  # Use first 10 notes as seed
                length=40,
                temperature=0.8
            )
            generated_sequences.append(generated[0, 10:].numpy())  # Remove seed part
        
        # Calculate perplexity
        perplexity = ResearchMetrics.calculate_perplexity(
            self.model, self.X_val[:100]  # Use subset for speed
        )
        
        # Calculate musical coherence
        coherence = ResearchMetrics.calculate_musical_coherence(generated_sequences)
        
        # Calculate diversity metrics
        diversity_metrics = ResearchMetrics.calculate_diversity_metrics(generated_sequences)
        
        # Log metrics
        self.history['perplexity'].append(perplexity)
        self.history['coherence'].append(coherence)
        self.history['diversity'].append(diversity_metrics['sequence_diversity'])
        
        print(f"Perplexity: {perplexity:.4f}")
        print(f"Musical Coherence: {coherence:.4f}")
        print(f"Sequence Diversity: {diversity_metrics['sequence_diversity']:.4f}")
        
        # Save generated samples
        for i, seq in enumerate(generated_sequences):
            try:
                midi_file = f"{self.experiment_dir}/samples/epoch_{epoch:02d}_sample_{i}.mid"
                sequences_to_midi([seq], midi_file)
            except Exception as e:
                print(f"Error saving MIDI sample: {e}")
    
    def plot_training_progress(self):
        """Plot comprehensive training progress"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Training loss and accuracy
        epochs = range(1, len(self.history['loss']) + 1)
        
        axes[0, 0].plot(epochs, self.history['loss'], 'b-', label='Training Loss')
        axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        axes[0, 1].plot(epochs, self.history['accuracy'], 'b-', label='Training Accuracy')
        axes[0, 1].plot(epochs, self.history['val_accuracy'], 'r-', label='Validation Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Research metrics
        if self.history['perplexity']:
            metric_epochs = range(0, len(self.history['loss']), 5)[:len(self.history['perplexity'])]
            
            axes[0, 2].plot(metric_epochs, self.history['perplexity'], 'g-', marker='o')
            axes[0, 2].set_title('Perplexity')
            axes[0, 2].set_xlabel('Epoch')
            axes[0, 2].set_ylabel('Perplexity')
            axes[0, 2].grid(True)
            
            axes[1, 0].plot(metric_epochs, self.history['coherence'], 'purple', marker='s')
            axes[1, 0].set_title('Musical Coherence')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Coherence Score')
            axes[1, 0].grid(True)
            
            axes[1, 1].plot(metric_epochs, self.history['diversity'], 'orange', marker='^')
            axes[1, 1].set_title('Sequence Diversity')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Diversity Score')
            axes[1, 1].grid(True)
        
        # Learning rate schedule
        axes[1, 2].text(0.1, 0.5, 'Training Configuration:\n\n' +
                       f"Model: Hybrid LSTM-Transformer\n" +
                       f"Parameters: {self.model.count_params():,}\n" +
                       f"Training Samples: {len(self.X_train):,}\n" +
                       f"Validation Samples: {len(self.X_val):,}",
                       transform=axes[1, 2].transAxes, fontsize=12,
                       verticalalignment='center', fontfamily='monospace')
        axes[1, 2].set_title('Model Information')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{self.experiment_dir}/plots/training_progress.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def train(self):
        """Main training loop"""
        print("Starting research model training...")
        print(f"Experiment directory: {self.experiment_dir}")
        
        # Load data
        X_train, y_train, X_val, y_val = self.load_data()
        
        # Create callbacks
        callbacks = self.create_callbacks()
        
        # Add style conditioning (random for now)
        batch_size = self.training_config.get('batch_size', 32)
        epochs = self.training_config.get('epochs', 100)
        
        # Training loop with custom fit
        print(f"\nStarting training for {epochs} epochs...")
        
        # Store keras history
        keras_history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        # Update history
        self.history['loss'].extend(keras_history.history['loss'])
        self.history['accuracy'].extend(keras_history.history['accuracy'])
        self.history['val_loss'].extend(keras_history.history['val_loss'])
        self.history['val_accuracy'].extend(keras_history.history['val_accuracy'])
        
        # Final evaluation
        self.calculate_research_metrics(epochs)
        
        # Plot results
        self.plot_training_progress()
        
        # Save final model
        final_model_path = f"{self.experiment_dir}/final_model.keras"
        self.model.save(final_model_path)
        
        # Save training history
        with open(f"{self.experiment_dir}/training_history.pkl", 'wb') as f:
            pickle.dump(self.history, f)
        
        print(f"\nTraining completed!")
        print(f"Final model saved to: {final_model_path}")
        print(f"Experiment data saved to: {self.experiment_dir}")
        
        return self.model, self.history

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train Research Hybrid Music Model')
    
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--d_model', type=int, default=256, help='Model dimension')
    parser.add_argument('--num_layers', type=int, default=4, help='Number of layers')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--lstm_units', type=int, default=256, help='LSTM units')
    parser.add_argument('--dropout_rate', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--sequence_length', type=int, default=50, help='Sequence length')
    parser.add_argument('--vocab_size', type=int, default=128, help='Vocabulary size')
    parser.add_argument('--data_path', type=str, default='data/processed/sequences.npy', 
                       help='Path to training data')
    
    args = parser.parse_args()
    
    # Configuration
    model_config = {
        'vocab_size': args.vocab_size,
        'd_model': args.d_model,
        'num_layers': args.num_layers,
        'num_heads': args.num_heads,
        'lstm_units': args.lstm_units,
        'dropout_rate': args.dropout_rate,
    }
    
    training_config = {
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'sequence_length': args.sequence_length,
        'early_stopping_patience': 10,
    }
    
    data_config = {
        'data_path': args.data_path,
        'midi_dir': 'data/midi_files',
    }
    
    # Create and run trainer
    trainer = ResearchTrainer(model_config, training_config, data_config)
    model, history = trainer.train()
    
    print("\n" + "="*60)
    print("RESEARCH MODEL TRAINING COMPLETED")
    print("="*60)
    print(f"Final validation loss: {history['val_loss'][-1]:.4f}")
    print(f"Final validation accuracy: {history['val_accuracy'][-1]:.4f}")
    if history['perplexity']:
        print(f"Final perplexity: {history['perplexity'][-1]:.4f}")
        print(f"Final coherence: {history['coherence'][-1]:.4f}")
        print(f"Final diversity: {history['diversity'][-1]:.4f}")
    print(f"Model parameters: {model.count_params():,}")
    print("="*60)

if __name__ == "__main__":
    main()