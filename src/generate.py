#!/usr/bin/env python3
"""
Command-line music generation script.
Allows generating music from the command line with various parameters.
"""

import os
import sys
import argparse
import logging
from datetime import datetime
import pickle

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from models.music_generator import MusicGenerator
from utils.music_utils import MusicUtils
from utils.audio_utils import AudioUtils
import config

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def find_latest_model():
    """Find the latest trained model."""
    models_dir = config.MODELS_DIR
    if not os.path.exists(models_dir):
        logger.error(f"Models directory not found: {models_dir}")
        return None
    
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.h5')]
    if not model_files:
        logger.error("No trained models found")
        return None
    
    # Get the latest model
    latest_model = max(model_files, key=lambda x: os.path.getctime(os.path.join(models_dir, x)))
    return os.path.join(models_dir, latest_model)

def load_note_mappings():
    """Load note mappings from processed data."""
    processed_data_path = os.path.join(config.PROCESSED_DIR, 'processed_sequences.pkl')
    if not os.path.exists(processed_data_path):
        logger.error("Processed data not found. Please train a model first.")
        return None, None
    
    with open(processed_data_path, 'rb') as f:
        data = pickle.load(f)
    
    return data['note_to_int'], data['int_to_note']

def generate_music(args):
    """
    Generate music based on command line arguments.
    
    Args:
        args: Parsed command line arguments
    """
    logger.info("Starting music generation...")
    
    # Find model
    if args.model_path:
        model_path = args.model_path
    else:
        model_path = find_latest_model()
        if not model_path:
            return False
    
    # Load note mappings
    note_to_int, int_to_note = load_note_mappings()
    if note_to_int is None:
        return False
    
    # Initialize generator
    try:
        generator = MusicGenerator(
            model_path=model_path,
            note_to_int=note_to_int,
            int_to_note=int_to_note,
            sequence_length=config.SEQUENCE_LENGTH
        )
        logger.info(f"Loaded model: {os.path.basename(model_path)}")
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False
    
    # Parse seed sequence if provided
    seed_sequence = None
    if args.seed:
        try:
            seed_notes = [note.strip() for note in args.seed.split(',')]
            seed_sequence = seed_notes
            logger.info(f"Using provided seed: {seed_sequence[:10]}...")
        except Exception as e:
            logger.warning(f"Error parsing seed sequence: {e}")
            seed_sequence = None
    
    # Generate random seed if not provided
    if seed_sequence is None:
        seed_sequence = generator.get_random_seed(length=config.SEQUENCE_LENGTH)
        logger.info("Using random seed sequence")
    
    # Calculate sequence length from duration and tempo
    quarter_notes_per_second = args.tempo / 60.0
    time_step = 0.25  # quarter note steps
    sequence_length = int(args.duration * quarter_notes_per_second / time_step)
    
    logger.info(f"Generating {sequence_length} events at {args.tempo} BPM for {args.duration} seconds")
    
    # Generate music
    try:
        if args.genre:
            generated_sequence = generator.generate_with_genre_style(
                seed_sequence=seed_sequence,
                genre=args.genre,
                length=sequence_length,
                temperature=args.temperature
            )
        else:
            generated_sequence = generator.generate_sequence(
                seed_sequence=seed_sequence,
                length=sequence_length,
                temperature=args.temperature,
                strategy=args.strategy
            )
        
        # Apply key constraint
        if args.key != 'C':
            generated_sequence = generator._transpose_to_key(generated_sequence, args.key)
        
        logger.info(f"Generated sequence with {len(generated_sequence)} events")
        
    except Exception as e:
        logger.error(f"Error generating music: {e}")
        return False
    
    # Create output filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output:
        base_filename = os.path.splitext(args.output)[0]
    else:
        genre_str = f"_{args.genre}" if args.genre else ""
        base_filename = f"generated{genre_str}_{timestamp}"
    
    # Convert to MIDI
    midi_filename = f"{base_filename}.mid"
    midi_path = os.path.join(config.GENERATED_MIDI_DIR, midi_filename)
    
    try:
        success = MusicUtils.sequence_to_midi(
            sequence=generated_sequence,
            output_path=midi_path,
            tempo_bpm=args.tempo
        )
        
        if success:
            logger.info(f"MIDI file saved: {midi_path}")
        else:
            logger.error("Failed to create MIDI file")
            return False
            
    except Exception as e:
        logger.error(f"Error creating MIDI file: {e}")
        return False
    
    # Convert to audio if requested
    if args.audio:
        audio_filename = f"{base_filename}.wav"
        audio_path = os.path.join(config.GENERATED_AUDIO_DIR, audio_filename)
        
        try:
            audio_utils = AudioUtils()
            audio_success = audio_utils.midi_to_audio(midi_path, audio_path)
            
            if audio_success:
                logger.info(f"Audio file saved: {audio_path}")
            else:
                logger.warning("Could not create audio file")
                
        except Exception as e:
            logger.warning(f"Error creating audio file: {e}")
    
    # Display statistics
    if args.stats:
        stats = MusicUtils.get_note_statistics(generated_sequence)
        print("\n=== Generation Statistics ===")
        print(f"Total events: {stats['total_events']}")
        print(f"Total notes: {stats['total_notes']}")
        print(f"Total rests: {stats['total_rests']}")
        print(f"Unique notes: {stats['unique_notes']}")
        print(f"Duration: {args.duration} seconds")
        print(f"Tempo: {args.tempo} BPM")
        print(f"Key: {args.key}")
        print(f"Temperature: {args.temperature}")
        
        if args.genre:
            print(f"Genre: {args.genre}")
        
        print("\nMost common notes:")
        for note, count in stats['most_common_notes'][:5]:
            print(f"  {note}: {count}")
    
    # Generate variations if requested
    if args.variations > 0:
        logger.info(f"Generating {args.variations} variations...")
        
        try:
            variations = generator.generate_variations(
                seed_sequence=seed_sequence,
                num_variations=args.variations,
                length=sequence_length,
                temperature_range=(args.temperature * 0.8, args.temperature * 1.2)
            )
            
            for i, variation in enumerate(variations):
                var_filename = f"{base_filename}_var_{i+1}.mid"
                var_path = os.path.join(config.GENERATED_MIDI_DIR, var_filename)
                
                MusicUtils.sequence_to_midi(variation, var_path, args.tempo)
                logger.info(f"Variation {i+1} saved: {var_path}")
                
        except Exception as e:
            logger.error(f"Error generating variations: {e}")
    
    logger.info("Music generation completed successfully!")
    return True

def list_models():
    """List available trained models."""
    models_dir = config.MODELS_DIR
    if not os.path.exists(models_dir):
        print("No models directory found")
        return
    
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.h5')]
    if not model_files:
        print("No trained models found")
        return
    
    print("Available models:")
    for model_file in model_files:
        model_path = os.path.join(models_dir, model_file)
        stats = os.stat(model_path)
        size_mb = stats.st_size / (1024 * 1024)
        created = datetime.fromtimestamp(stats.st_ctime)
        
        print(f"  {model_file}")
        print(f"    Size: {size_mb:.1f} MB")
        print(f"    Created: {created.strftime('%Y-%m-%d %H:%M:%S')}")
        print()

def main():
    parser = argparse.ArgumentParser(description='Generate music using trained AI models')
    
    # Model selection
    parser.add_argument('--model-path', type=str,
                       help='Path to specific model (uses latest if not specified)')
    parser.add_argument('--list-models', action='store_true',
                       help='List available models and exit')
    
    # Generation parameters
    parser.add_argument('--genre', choices=['classical', 'jazz', 'pop', 'electronic', 'ambient'],
                       help='Musical genre style')
    parser.add_argument('--tempo', type=int, default=120,
                       help='Tempo in BPM (default: 120)')
    parser.add_argument('--key', default='C',
                       choices=['C', 'C#', 'Db', 'D', 'D#', 'Eb', 'E', 'F', 'F#', 'Gb', 'G', 'G#', 'Ab', 'A', 'A#', 'Bb', 'B'],
                       help='Musical key (default: C)')
    parser.add_argument('--duration', type=int, default=30,
                       help='Duration in seconds (default: 30)')
    parser.add_argument('--temperature', type=float, default=1.0,
                       help='Generation temperature/creativity (default: 1.0)')
    parser.add_argument('--strategy', choices=['sampling', 'greedy', 'top_k', 'nucleus'],
                       default='sampling', help='Generation strategy (default: sampling)')
    
    # Seed and variations
    parser.add_argument('--seed', type=str,
                       help='Comma-separated seed notes (e.g., "60,64,67")')
    parser.add_argument('--variations', type=int, default=0,
                       help='Number of variations to generate (default: 0)')
    
    # Output options
    parser.add_argument('--output', type=str,
                       help='Base filename for output (without extension)')
    parser.add_argument('--audio', action='store_true',
                       help='Also generate audio file')
    parser.add_argument('--stats', action='store_true',
                       help='Display generation statistics')
    
    args = parser.parse_args()
    
    # Handle list models
    if args.list_models:
        list_models()
        return
    
    # Validate parameters
    if not (1 <= args.tempo <= 300):
        parser.error("Tempo must be between 1 and 300 BPM")
    
    if not (1 <= args.duration <= 600):
        parser.error("Duration must be between 1 and 600 seconds")
    
    if not (0.1 <= args.temperature <= 3.0):
        parser.error("Temperature must be between 0.1 and 3.0")
    
    # Create output directories
    os.makedirs(config.GENERATED_MIDI_DIR, exist_ok=True)
    os.makedirs(config.GENERATED_AUDIO_DIR, exist_ok=True)
    
    # Generate music
    success = generate_music(args)
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()