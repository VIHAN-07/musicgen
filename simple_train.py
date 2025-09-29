#!/usr/bin/env python3
"""
Super simple training script that just creates a working model
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
import numpy as np
from pathlib import Path
import os

def main():
    print("🎵 Simple AI Music Model Training 🎵")
    print("=" * 50)
    
    # Create simple training data
    notes = ['REST', '60', '62', '64', '65', '67', '69', '71', '72']
    note_to_int = {note: i for i, note in enumerate(notes)}
    int_to_note = {i: note for i, note in enumerate(notes)}
    vocab_size = len(notes)
    sequence_length = 4
    
    # Create training sequences
    sequences = [
        [0, 1, 2, 3, 4, 5, 6, 7],  # C major scale up
        [7, 6, 5, 4, 3, 2, 1, 0],  # C major scale down
        [0, 3, 6, 0, 3, 6, 8, 0],  # Simple pattern
        [6, 5, 3, 1, 0, 1, 3, 6],  # Another pattern
    ]
    
    # Prepare training data
    X, y = [], []
    for sequence in sequences:
        for i in range(len(sequence) - sequence_length):
            X.append(sequence[i:i + sequence_length])
            y.append(sequence[i + sequence_length])
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"Training data shape: {X.shape}")
    print(f"Target data shape: {y.shape}")
    print(f"Vocabulary size: {vocab_size}")
    
    # Create simple model
    print("\\nCreating model...")
    model = Sequential([
        Embedding(vocab_size, 50, input_length=sequence_length),
        LSTM(100, return_sequences=True),
        LSTM(100),
        Dense(100, activation='relu'),
        Dropout(0.3),
        Dense(vocab_size, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model summary:")
    model.summary()
    
    # Train model
    print("\\nTraining model...")
    history = model.fit(
        X, y,
        epochs=50,
        batch_size=2,
        verbose=1,
        validation_split=0.2
    )
    
    print("\\nTraining completed!")
    
    # Save model and mappings
    model_dir = Path('models/saved_models')
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the model
    model_path = model_dir / 'simple_model.h5'
    model.save(str(model_path))
    print(f"Model saved to: {model_path}")
    
    # Save mappings
    mappings_path = model_dir / 'note_mappings.npz'
    np.savez(str(mappings_path), 
             note_to_int=note_to_int, 
             int_to_note=int_to_note,
             vocab_size=vocab_size,
             sequence_length=sequence_length)
    print(f"Mappings saved to: {mappings_path}")
    
    # Test generation
    print("\\nTesting generation...")
    seed = X[0].reshape(1, -1)
    prediction = model.predict(seed, verbose=0)
    predicted_note = np.argmax(prediction[0])
    print(f"Seed: {[int_to_note[i] for i in X[0]]}")
    print(f"Predicted next note: {int_to_note[predicted_note]}")
    
    print("\\n✅ Training completed successfully!")
    print("Your model is ready! You can now use the web interface.")
    
    return True

if __name__ == "__main__":
    main()