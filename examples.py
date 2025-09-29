#!/usr/bin/env python3
"""
Example script demonstrating various features of the AI Music Generator.
"""

import os
import sys
import time
import logging

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing.midi_processor import MidiProcessor
from preprocessing.data_loader import MusicDataLoader
from models.lstm_model import MusicLSTM
from models.music_generator import MusicGenerator
from utils.music_utils import MusicUtils
from utils.audio_utils import AudioUtils
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def example_preprocessing():
    """Example of preprocessing MIDI files."""
    print("\n" + "="*50)
    print("EXAMPLE 1: Preprocessing MIDI Files")
    print("="*50)
    
    # Initialize processor
    processor = MidiProcessor()
    
    # Create some example sequences (simulating MIDI processing)
    example_sequences = [
        ['60', '64', '67', '72', 'REST', '60', '64', '67'],  # C major chord progression
        ['65', '69', '72', '77', 'REST', '65', '69', '72'],  # F major chord progression
        ['67', '71', '74', '79', 'REST', '67', '71', '74'],  # G major chord progression
    ]
    
    # Get statistics
    data_loader = MusicDataLoader()
    stats = data_loader.get_sequence_statistics(example_sequences)
    
    print(f"Total sequences: {stats['total_sequences']}")
    print(f"Average sequence length: {stats['avg_sequence_length']:.1f}")
    print(f"Unique notes: {stats['unique_notes']}")
    print("Most common notes:")
    for note, count in stats['most_common_notes'][:3]:
        print(f"  {note}: {count}")

def example_model_creation():
    """Example of creating and configuring models."""
    print("\n" + "="*50)
    print("EXAMPLE 2: Model Creation")
    print("="*50)
    
    # Create LSTM model
    lstm_model = MusicLSTM(
        vocab_size=129,
        sequence_length=50,
        embedding_dim=128,
        lstm_units=256,
        dropout_rate=0.3
    )
    
    # Build different architectures
    architectures = ['simple', 'bidirectional', 'deep']
    
    for arch in architectures:
        model = lstm_model.build_model(arch)
        param_count = model.count_params()
        print(f"{arch.capitalize()} LSTM: {param_count:,} parameters")

def example_sequence_conversion():
    """Example of converting sequences to MIDI."""
    print("\n" + "="*50)
    print("EXAMPLE 3: Sequence to MIDI Conversion")
    print("="*50)
    
    # Create a simple melody
    melody = ['60', '62', '64', '65', '67', '69', '71', '72',  # C major scale up
              '72', '71', '69', '67', '65', '64', '62', '60']  # C major scale down
    
    # Add some rhythm
    full_sequence = []
    for note in melody:
        full_sequence.append(note)
        full_sequence.append('REST')  # Add rest between notes
    
    # Convert to MIDI
    output_path = os.path.join(config.GENERATED_MIDI_DIR, 'example_melody.mid')
    os.makedirs(config.GENERATED_MIDI_DIR, exist_ok=True)
    
    success = MusicUtils.sequence_to_midi(
        sequence=full_sequence,
        output_path=output_path,
        tempo_bpm=120
    )
    
    if success:
        print(f"Example melody saved to: {output_path}")
        
        # Get statistics
        stats = MusicUtils.get_note_statistics(full_sequence)
        print(f"Sequence length: {len(full_sequence)} events")
        print(f"Notes: {stats['total_notes']}, Rests: {stats['total_rests']}")
    else:
        print("Failed to create MIDI file")

def example_music_generation_simulation():
    """Simulate music generation process."""
    print("\n" + "="*50)
    print("EXAMPLE 4: Music Generation Simulation")
    print("="*50)
    
    # Create example note mappings
    notes = [str(i) for i in range(60, 85)] + ['REST']  # C4 to C6 + rest
    note_to_int = {note: i for i, note in enumerate(notes)}
    int_to_note = {i: note for i, note in enumerate(notes)}
    
    print(f"Vocabulary size: {len(notes)} notes")
    print("Note range: C4 (60) to C6 (84)")
    
    # Simulate generation parameters
    genres = ['classical', 'jazz', 'pop', 'ambient']
    for genre in genres:
        print(f"\n{genre.capitalize()} style characteristics:")
        if genre == 'classical':
            print("  - Lower temperature (0.8)")
            print("  - Structured patterns")
            print("  - Common keys: C, G, D, F")
        elif genre == 'jazz':
            print("  - Higher temperature (1.2)")
            print("  - Syncopated rhythms")
            print("  - Extended chords")
        elif genre == 'pop':
            print("  - Medium temperature (1.0)")
            print("  - Repetitive patterns")
            print("  - Simple progressions")
        elif genre == 'ambient':
            print("  - Lower temperature (0.9)")
            print("  - Sparse textures")
            print("  - Long sustained notes")

def example_audio_processing():
    """Example of audio processing capabilities."""
    print("\n" + "="*50)
    print("EXAMPLE 5: Audio Processing")
    print("="*50)
    
    # Initialize audio utils
    audio_utils = AudioUtils()
    
    # Example MIDI file (if it exists)
    midi_path = os.path.join(config.GENERATED_MIDI_DIR, 'example_melody.mid')
    
    if os.path.exists(midi_path):
        audio_path = os.path.join(config.GENERATED_AUDIO_DIR, 'example_melody.wav')
        os.makedirs(config.GENERATED_AUDIO_DIR, exist_ok=True)
        
        print(f"Converting MIDI to audio...")
        success = audio_utils.midi_to_audio(midi_path, audio_path)
        
        if success:
            print(f"Audio file created: {audio_path}")
            
            # Get audio info
            info = audio_utils.get_audio_info(audio_path)
            if info:
                print(f"Duration: {info['duration']:.1f} seconds")
                print(f"Sample rate: {info['sample_rate']} Hz")
        else:
            print("Audio conversion failed (normal if no synthesis tools available)")
    else:
        print("No MIDI file found to convert")

def example_parameter_effects():
    """Example showing effects of different parameters."""
    print("\n" + "="*50)
    print("EXAMPLE 6: Parameter Effects")
    print("="*50)
    
    print("Temperature effects on creativity:")
    temperatures = [0.5, 1.0, 1.5, 2.0]
    for temp in temperatures:
        if temp <= 0.7:
            creativity = "Conservative - predictable patterns"
        elif temp <= 1.0:
            creativity = "Balanced - good mix of structure and variation"
        elif temp <= 1.5:
            creativity = "Creative - more experimental"
        else:
            creativity = "Experimental - very unpredictable"
        
        print(f"  Temperature {temp}: {creativity}")
    
    print("\nTempo recommendations by genre:")
    tempo_ranges = {
        'ballad': (60, 80),
        'classical': (80, 140),
        'pop': (90, 140),
        'jazz': (100, 180),
        'electronic': (110, 150)
    }
    
    for genre, (min_bpm, max_bpm) in tempo_ranges.items():
        print(f"  {genre.capitalize()}: {min_bpm}-{max_bpm} BPM")

def main():
    """Run all examples."""
    print("🎵 AI Music Generator - Examples & Demonstrations 🎵")
    
    # Create necessary directories
    os.makedirs(config.GENERATED_MIDI_DIR, exist_ok=True)
    os.makedirs(config.GENERATED_AUDIO_DIR, exist_ok=True)
    
    # Run examples
    try:
        example_preprocessing()
        time.sleep(1)
        
        example_model_creation()
        time.sleep(1)
        
        example_sequence_conversion()
        time.sleep(1)
        
        example_music_generation_simulation()
        time.sleep(1)
        
        example_audio_processing()
        time.sleep(1)
        
        example_parameter_effects()
        
        print("\n" + "="*50)
        print("🎉 All examples completed successfully!")
        print("="*50)
        print("\nTo get started with real music generation:")
        print("1. Add MIDI files to data/midi_files/")
        print("2. Run: python src/train.py --preprocess --train")
        print("3. Generate music: python src/generate.py --genre classical")
        print("4. Or use web interface: python src/web/app.py")
        
    except Exception as e:
        logger.error(f"Example failed: {e}")
        print("\nSome examples may fail if dependencies are not fully installed.")
        print("Run 'python setup.py' to check your installation.")

if __name__ == "__main__":
    main()