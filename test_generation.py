#!/usr/bin/env python3
"""
Simple test script to generate music with our trained model
"""

import tensorflow as tf
import numpy as np
from pathlib import Path
import pretty_midi

def generate_music():
    """Generate music using our trained model"""
    
    print("🎵 Testing Music Generation 🎵")
    print("=" * 40)
    
    # Load the model
    model_path = 'models/saved_models/simple_model.h5'
    if not Path(model_path).exists():
        print("❌ Model not found. Please run simple_train.py first.")
        return
    
    print("Loading model...")
    model = tf.keras.models.load_model(model_path)
    
    # Load mappings
    mappings_path = 'models/saved_models/note_mappings.npz'
    data = np.load(mappings_path, allow_pickle=True)
    note_to_int = data['note_to_int'].item()
    int_to_note = data['int_to_note'].item()
    sequence_length = int(data['sequence_length'])
    
    print(f"Available notes: {list(note_to_int.keys())}")
    print(f"Sequence length: {sequence_length}")
    
    # Create seed sequence
    seed_notes = ['60', '62', '64', '65']  # C-D-E-F
    seed_sequence = [note_to_int[note] for note in seed_notes]
    
    print(f"\\nSeed sequence: {seed_notes}")
    
    # Generate music
    generated = seed_sequence.copy()
    num_notes_to_generate = 16
    
    print("Generating music...")
    for i in range(num_notes_to_generate):
        # Prepare input
        input_seq = np.array([generated[-sequence_length:]])
        
        # Predict next note
        prediction = model.predict(input_seq, verbose=0)[0]
        
        # Sample with some randomness
        temperature = 0.8
        prediction = np.log(prediction + 1e-8) / temperature
        prediction = tf.nn.softmax(prediction).numpy()
        
        next_note = np.random.choice(len(prediction), p=prediction)
        generated.append(next_note)
        
        # Convert to note name for display
        note_name = int_to_note[next_note]
        print(f"Step {i+1}: Generated {note_name}")
    
    # Convert generated sequence to notes
    generated_notes = [int_to_note[note_int] for note_int in generated[-num_notes_to_generate:]]
    
    print(f"\\n🎼 Generated sequence: {generated_notes}")
    
    # Create MIDI file
    print("\\nCreating MIDI file...")
    pm = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)  # Piano
    
    time = 0
    note_duration = 0.5  # Half second per note
    
    for note_str in generated_notes:
        if note_str != 'REST':
            try:
                pitch = int(note_str)
                note = pretty_midi.Note(
                    velocity=80,
                    pitch=pitch,
                    start=time,
                    end=time + note_duration
                )
                instrument.notes.append(note)
            except ValueError:
                pass  # Skip invalid notes
        time += note_duration
    
    pm.instruments.append(instrument)
    
    # Save MIDI file
    output_dir = Path('outputs/generated_midi')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / 'test_generation.mid'
    
    pm.write(str(output_file))
    print(f"✅ MIDI file saved to: {output_file}")
    
    print("\\n🎵 Music generation completed successfully!")
    print("You can play the generated MIDI file or use the web interface.")

if __name__ == "__main__":
    generate_music()