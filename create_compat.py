#!/usr/bin/env python3
"""
Create compatibility files for the web interface
"""

import numpy as np
import pickle
from pathlib import Path

def create_compatibility_files():
    """Create the files needed for the web interface to work with our simple model"""
    
    print("Creating compatibility files for web interface...")
    
    # Load our saved mappings
    mappings_path = Path('models/saved_models/note_mappings.npz')
    if not mappings_path.exists():
        print("❌ Note mappings not found. Please run simple_train.py first.")
        return False
    
    data = np.load(str(mappings_path), allow_pickle=True)
    note_to_int = data['note_to_int'].item()
    int_to_note = data['int_to_note'].item()
    vocab_size = int(data['vocab_size'])
    sequence_length = int(data['sequence_length'])
    
    print(f"Loaded mappings: {len(note_to_int)} notes, sequence length: {sequence_length}")
    
    # Create processed data directory
    processed_dir = Path('data/processed')
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Save mappings in the format expected by the web app
    mappings_file = processed_dir / 'note_mappings.pkl'
    with open(mappings_file, 'wb') as f:
        pickle.dump({
            'note_to_int': note_to_int,
            'int_to_note': int_to_note,
            'vocab_size': vocab_size,
            'sequence_length': sequence_length
        }, f)
    
    # Create some dummy processed sequences (the web app expects this)
    sequences_file = processed_dir / 'sequences.npy'
    dummy_sequences = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]])
    np.save(str(sequences_file), dummy_sequences)
    
    # Create metadata file
    metadata_file = processed_dir / 'metadata.json'
    import json
    metadata = {
        'total_sequences': len(dummy_sequences),
        'vocab_size': vocab_size,
        'sequence_length': sequence_length,
        'notes': list(note_to_int.keys()),
        'model_file': 'simple_model.h5',
        'created_at': '2025-09-30T00:00:00'
    }
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Created compatibility files:")
    print(f"   - {mappings_file}")
    print(f"   - {sequences_file}")
    print(f"   - {metadata_file}")
    
    # Copy our model to the expected location
    import shutil
    source_model = Path('models/saved_models/simple_model.h5')
    target_model = Path('models/saved_models/latest_model.h5')
    if source_model.exists():
        shutil.copy2(source_model, target_model)
        print(f"   - Copied model to {target_model}")
    
    print("\\n🎵 Web interface should now work! Try refreshing the page.")
    return True

if __name__ == "__main__":
    create_compatibility_files()