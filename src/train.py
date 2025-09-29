#!/usr/bin/env python3
"""
Training script for music generation models.
Handles data loading, model training, and evaluation.
"""

import os
import sys
import argparse
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from preprocessing.midi_processor import MidiProcessor
from preprocessing.data_loader import MusicDataLoader
from models.lstm_model import MusicLSTM, MusicGRU
import config

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def setup_directories():
    """Create necessary directories if they don't exist."""
    directories = [
        config.MIDI_DIR,
        config.PROCESSED_DIR,
        config.MODELS_DIR,
        config.GENERATED_MIDI_DIR,
        config.GENERATED_AUDIO_DIR
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Directory ready: {directory}")

def preprocess_data(args):
    """
    Preprocess MIDI files for training.
    
    Args:
        args: Command line arguments
    """
    logger.info("Starting data preprocessing...")
    
    processor = MidiProcessor(min_note=config.MIN_NOTE, max_note=config.MAX_NOTE)
    
    # Process MIDI files
    sequences, metadata = processor.process_directory(config.MIDI_DIR)
    
    if not sequences:
        logger.error("No MIDI files found or processed successfully!")
        logger.info(f"Please add MIDI files to: {config.MIDI_DIR}")
        return False
    
    # Get statistics
    data_loader = MusicDataLoader(sequence_length=config.SEQUENCE_LENGTH)
    stats = data_loader.get_sequence_statistics(sequences)
    
    logger.info("Data Statistics:")
    for key, value in stats.items():
        if key != 'most_common_notes':
            logger.info(f"  {key}: {value}")
    
    logger.info("Most common notes:")
    for note, count in stats['most_common_notes'][:5]:
        logger.info(f"  {note}: {count}")
    
    # Filter sequences by length
    sequences = data_loader.filter_sequences_by_length(
        sequences, 
        min_length=config.SEQUENCE_LENGTH + 1
    )
    
    # Apply data augmentation if requested
    if args.augment:
        logger.info("Applying data augmentation...")
        sequences = data_loader.augment_sequences(sequences, transposition_range=6)
    
    # Save processed data
    processed_path = os.path.join(config.PROCESSED_DIR, 'processed_sequences.pkl')
    processor.save_processed_data(sequences, metadata, processed_path)
    
    logger.info(f"Preprocessing completed! Processed {len(sequences)} sequences.")
    return True

def train_model(args):
    """
    Train the music generation model.
    
    Args:
        args: Command line arguments
    """
    logger.info("Starting model training...")
    
    # Load processed data
    processed_path = os.path.join(config.PROCESSED_DIR, 'processed_sequences.pkl')
    
    if not os.path.exists(processed_path):
        logger.error(f"Processed data not found at {processed_path}")
        logger.info("Please run preprocessing first: python train.py --preprocess")
        return False
    
    data_loader = MusicDataLoader(sequence_length=config.SEQUENCE_LENGTH)
    data = data_loader.prepare_data_for_training(
        processed_path, 
        test_size=0.2, 
        validation_size=0.1
    )
    
    logger.info(f"Training data shape: {data['X_train'].shape}")
    logger.info(f"Vocabulary size: {data['vocab_size']}")
    
    # Initialize model
    if args.model_type == 'lstm':
        model_class = MusicLSTM
    elif args.model_type == 'gru':
        model_class = MusicGRU
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    
    music_model = model_class(
        vocab_size=data['vocab_size'],
        sequence_length=config.SEQUENCE_LENGTH,
        embedding_dim=config.EMBEDDING_DIM,
        lstm_units=config.LSTM_UNITS,
        dropout_rate=config.DROPOUT_RATE,
        learning_rate=config.LEARNING_RATE
    )
    
    # Build model with specified architecture
    model = music_model.build_model(args.architecture)
    
    # Print model summary
    logger.info("Model architecture:")
    model.summary()
    
    # Prepare model save path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"{args.model_type}_{args.architecture}_{timestamp}.h5"
    model_save_path = os.path.join(config.MODELS_DIR, model_name)
    
    # Train model
    logger.info("Starting training...")
    history = music_model.train_model(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        epochs=args.epochs,
        batch_size=config.BATCH_SIZE,
        model_save_path=model_save_path
    )
    
    # Save training history and metadata
    history_path = os.path.join(config.MODELS_DIR, f"history_{timestamp}.pkl")
    import pickle
    with open(history_path, 'wb') as f:
        pickle.dump({
            'history': history,
            'model_params': {
                'vocab_size': data['vocab_size'],
                'sequence_length': config.SEQUENCE_LENGTH,
                'architecture': args.architecture,
                'model_type': args.model_type
            },
            'note_mappings': {
                'note_to_int': data['note_to_int'],
                'int_to_note': data['int_to_note']
            }
        }, f)
    
    logger.info(f"Training completed! Model saved to: {model_save_path}")
    logger.info(f"Training history saved to: {history_path}")
    
    # Plot training history
    plot_training_history(history, timestamp)
    
    return True

def plot_training_history(history, timestamp):
    """
    Plot and save training history.
    
    Args:
        history: Training history dictionary
        timestamp: Timestamp for file naming
    """
    try:
        plt.figure(figsize=(12, 4))
        
        # Plot loss
        plt.subplot(1, 2, 1)
        plt.plot(history['loss'], label='Training Loss')
        plt.plot(history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # Plot accuracy
        plt.subplot(1, 2, 2)
        plt.plot(history['accuracy'], label='Training Accuracy')
        plt.plot(history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(config.MODELS_DIR, f"training_history_{timestamp}.png")
        plt.savefig(plot_path)
        plt.close()
        
        logger.info(f"Training history plot saved to: {plot_path}")
        
    except Exception as e:
        logger.warning(f"Could not save training plot: {e}")

def evaluate_model(args):
    """
    Evaluate a trained model.
    
    Args:
        args: Command line arguments
    """
    logger.info("Evaluating model...")
    
    if not args.model_path:
        logger.error("Please specify --model_path for evaluation")
        return False
    
    # Load test data
    processed_path = os.path.join(config.PROCESSED_DIR, 'processed_sequences.pkl')
    data_loader = MusicDataLoader(sequence_length=config.SEQUENCE_LENGTH)
    data = data_loader.prepare_data_for_training(processed_path)
    
    # Load and evaluate model
    import tensorflow as tf
    model = tf.keras.models.load_model(args.model_path)
    
    test_loss, test_accuracy = model.evaluate(data['X_test'], data['y_test'], verbose=1)
    
    logger.info(f"Test Loss: {test_loss:.4f}")
    logger.info(f"Test Accuracy: {test_accuracy:.4f}")
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Train music generation models')
    
    # Main operations
    parser.add_argument('--preprocess', action='store_true', 
                       help='Preprocess MIDI files')
    parser.add_argument('--train', action='store_true', 
                       help='Train model')
    parser.add_argument('--evaluate', action='store_true', 
                       help='Evaluate model')
    
    # Training parameters
    parser.add_argument('--model_type', choices=['lstm', 'gru'], default='lstm',
                       help='Type of model to train')
    parser.add_argument('--architecture', 
                       choices=['simple', 'bidirectional', 'deep', 'attention', 'hybrid'],
                       default='simple', help='Model architecture')
    parser.add_argument('--epochs', type=int, default=config.EPOCHS,
                       help='Number of training epochs')
    parser.add_argument('--augment', action='store_true',
                       help='Apply data augmentation')
    
    # Evaluation parameters
    parser.add_argument('--model_path', type=str,
                       help='Path to model for evaluation')
    
    args = parser.parse_args()
    
    # Setup directories
    setup_directories()
    
    # Execute requested operations
    if args.preprocess:
        if not preprocess_data(args):
            sys.exit(1)
    
    if args.train:
        if not train_model(args):
            sys.exit(1)
    
    if args.evaluate:
        if not evaluate_model(args):
            sys.exit(1)
    
    # If no operation specified, show help
    if not any([args.preprocess, args.train, args.evaluate]):
        parser.print_help()
        print("\nExample usage:")
        print("  python train.py --preprocess --augment")
        print("  python train.py --train --model_type lstm --architecture bidirectional")
        print("  python train.py --evaluate --model_path models/saved_models/model.h5")

if __name__ == "__main__":
    main()