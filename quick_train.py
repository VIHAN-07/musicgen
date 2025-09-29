#!/usr/bin/env python3
"""
Quick training script to train the music generation model
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add the src directory to the path
sys.path.append(str(Path(__file__).parent / 'src'))

# Import configuration and modules
import config
from models.lstm_model import MusicLSTM
import pretty_midi

def create_simple_training_data():
    """Create simple training sequences directly"""
    
    # Define note mappings
    notes = ['REST', '60', '62', '64', '65', '67', '69', '71', '72']
    note_to_int = {note: i for i, note in enumerate(notes)}
    int_to_note = {i: note for i, note in enumerate(notes)}
    
    # Create simple musical sequences
    sequences = [
        # C major scale up
        ['60', '62', '64', '65', '67', '69', '71', '72'],
        # C major scale down
        ['72', '71', '69', '67', '65', '64', '62', '60'],
        # Simple melody 1
        ['60', '64', '67', '60', '64', '67', '72', '60'],
        # Simple melody 2
        ['67', '65', '64', '62', '60', '62', '64', '67'],
        # With rests
        ['60', 'REST', '64', 'REST', '67', 'REST', '72', 'REST'],
    ]
    
    # Convert to integer sequences
    int_sequences = []
    for seq in sequences:
        int_seq = [note_to_int[note] for note in seq]
        int_sequences.append(int_seq)
    
    return int_sequences, note_to_int, int_to_note

def prepare_training_data(sequences, sequence_length=4):
    """Prepare training data from sequences"""
    X, y = [], []
    
    for sequence in sequences:
        for i in range(len(sequence) - sequence_length):
            X.append(sequence[i:i + sequence_length])
            y.append(sequence[i + sequence_length])
    
    return np.array(X), np.array(y)

def main():
    print("🎵 Quick Training for AI Music Generator 🎵")
    print("=" * 50)
    
    # Create training data
    print("Creating training data...")
    sequences, note_to_int, int_to_note = create_simple_training_data()
    vocab_size = len(note_to_int)
    
    print(f"Vocabulary size: {vocab_size}")
    print(f"Notes: {list(note_to_int.keys())}")
    
    # Prepare sequences for training
    sequence_length = 4
    X, y = prepare_training_data(sequences, sequence_length)
    
    print(f"Training samples: {len(X)}")
    print(f"Input shape: {X.shape}")
    
    # Create model
    print("\nCreating model...")
    model = MusicLSTM(vocab_size=vocab_size, sequence_length=sequence_length,
                      embedding_dim=50, lstm_units=128, dropout_rate=0.3)
    
    # Build model
    model.build_simple_lstm()
    print("Model architecture:")
    model.model.summary()
    
    # Train model
    print("\nStarting training...")
    try:
        history = model.train(X, y, epochs=20, batch_size=2, validation_split=0.2)
        print("Training completed successfully!")
        
        # Save model
        model_dir = Path('models/saved_models')
        model_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = model_dir / 'quick_trained_model.h5'
        model.save_model(str(model_path))
        print(f"Model saved to: {model_path}")
        
        # Save note mappings
        mappings_path = model_dir / 'note_mappings.npz'
        np.savez(str(mappings_path), 
                note_to_int=note_to_int, 
                int_to_note=int_to_note,
                vocab_size=vocab_size)
        print(f"Note mappings saved to: {mappings_path}")
        
        # Test generation
        print("\nTesting generation...")
        seed_sequence = X[0]  # Use first training sequence as seed
        generated = model.generate_sequence(seed_sequence, length=8, temperature=0.8)
        
        print("Generated sequence (as integers):", generated)
        generated_notes = [int_to_note[note] for note in generated]
        print("Generated sequence (as notes):", generated_notes)
        
        print("\n✅ Training completed successfully!")
        print("You can now use the web interface to generate music!")
        
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎼 Your model is ready! Start the web app with:")
        print("python src/web/app.py")
    else:
        print("\n❌ Training failed. Check the error messages above.")