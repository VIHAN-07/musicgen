from flask import Flask, render_template, request, jsonify, send_file, url_for
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import os
import sys
import json
import logging
from datetime import datetime
import threading
import time

# Add parent directories to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import config
from models.dual_music_generator import get_music_generator
from utils.music_utils import MusicUtils
from utils.audio_utils import AudioUtils

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__, 
           template_folder=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'templates'),
           static_folder=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'static'))

app.config['SECRET_KEY'] = 'music_generation_secret_key'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables
music_generator = get_music_generator()
audio_utils = AudioUtils()
generation_in_progress = False

def transpose_to_key(sequence, target_key):
    """Transpose sequence to target key (simplified)."""
    key_offsets = {
        'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
        'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8,
        'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11
    }
    
    offset = key_offsets.get(target_key, 0)
    if offset == 0:
        return sequence
    
    transposed = []
    for note in sequence:
        if note == 'REST':
            transposed.append('REST')
        else:
            try:
                note_num = int(note)
                new_note = note_num + offset
                if 21 <= new_note <= 108:
                    transposed.append(str(new_note))
                else:
                    transposed.append(note)  # Keep original if out of range
            except ValueError:
                transposed.append(note)  # Keep complex notes as is
    
    return transposed

@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')

@app.route('/api/generate', methods=['POST'])
def generate_music():
    """Generate music based on user parameters."""
    global generation_in_progress
    
    if generation_in_progress:
        return jsonify({'error': 'Generation already in progress'}), 429
    
    try:
        generation_in_progress = True
        
        # Get parameters from request
        data = request.json
        genre = data.get('genre', 'classical')
        tempo = int(data.get('tempo', 120))
        key = data.get('key', 'C')
        duration = int(data.get('duration', 30))
        temperature = float(data.get('temperature', 1.0))
        model_type = data.get('model_type', music_generator.get_current_model())
        use_seed = data.get('use_seed', False)
        seed_notes = data.get('seed_notes', [])
        
        # Switch model if different from current
        if model_type != music_generator.get_current_model():
            try:
                music_generator.switch_model(model_type)
            except ValueError as e:
                return jsonify({'error': str(e)}), 400
        
        # Calculate sequence length from duration and tempo
        # Each note has duration: time_step * (60.0 / tempo_bpm) seconds
        time_step = 0.25  # quarter note steps
        note_duration_seconds = time_step * (60.0 / tempo)
        sequence_length = int(duration / note_duration_seconds)
        sequence_length = min(sequence_length, 500)  # Increased reasonable limit for longer sequences
        
        logger.info(f"Generating music: model={model_type}, genre={genre}, tempo={tempo}, key={key}, duration={duration}s")
        
        # Generate seed sequence if not provided
        if use_seed and seed_notes:
            seed_sequence = seed_notes
        else:
            seed_sequence = None
        
        # Generate music
        generated_sequence = music_generator.generate_sequence(
            length=sequence_length,
            temperature=temperature,
            seed=seed_sequence
        )
        
        # Apply key constraint (simple transposition)
        if key != 'C':
            generated_sequence = transpose_to_key(generated_sequence, key)
        
        # Create output filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"generated_{genre}_{timestamp}"
        
        # Convert to MIDI
        midi_path = os.path.join(config.GENERATED_MIDI_DIR, f"{filename}.mid")
        success = MusicUtils.sequence_to_midi(
            sequence=generated_sequence,
            output_path=midi_path,
            tempo_bpm=tempo
        )
        
        if not success:
            return jsonify({'error': 'Failed to generate MIDI file'}), 500
        
        # Convert to audio
        audio_path = os.path.join(config.GENERATED_AUDIO_DIR, f"{filename}.wav")
        audio_success = audio_utils.midi_to_audio(midi_path, audio_path)
        
        # Get statistics
        stats = MusicUtils.get_note_statistics(generated_sequence)
        
        result = {
            'success': True,
            'filename': filename,
            'midi_file': f"/download/midi/{filename}.mid",
            'audio_file': f"/download/audio/{filename}.wav" if audio_success else None,
            'sequence_length': len(generated_sequence),
            'model_used': music_generator.get_current_model(),
            'statistics': {
                'total_events': stats['total_events'],
                'total_notes': stats['total_notes'],
                'total_rests': stats['total_rests'],
                'unique_notes': stats['unique_notes'],
                'most_common_notes': stats['most_common_notes'][:5]
            },
            'parameters': {
                'genre': genre,
                'tempo': tempo,
                'key': key,
                'duration': duration,
                'temperature': temperature,
                'model_type': model_type
            }
        }
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error generating music: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        generation_in_progress = False

@app.route('/api/generate_variations', methods=['POST'])
def generate_variations():
    """Generate multiple variations of a piece."""
    try:
        data = request.json
        base_filename = data.get('base_filename')
        num_variations = int(data.get('num_variations', 3))
        temperature_range = data.get('temperature_range', [0.8, 1.2])
        
        # Load the base sequence from the MIDI file
        midi_path = os.path.join(config.GENERATED_MIDI_DIR, f"{base_filename}.mid")
        if not os.path.exists(midi_path):
            return jsonify({'error': 'Base file not found'}), 404
        
        # For simplicity, use a random seed for variations
        seed_sequence = music_generator.get_random_seed()
        
        # Generate variations
        variations = music_generator.generate_variations(
            seed_sequence=seed_sequence,
            num_variations=num_variations,
            length=100,
            temperature_range=tuple(temperature_range)
        )
        
        variation_files = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for i, variation in enumerate(variations):
            var_filename = f"{base_filename}_var_{i+1}_{timestamp}"
            var_midi_path = os.path.join(config.GENERATED_MIDI_DIR, f"{var_filename}.mid")
            
            MusicUtils.sequence_to_midi(variation, var_midi_path)
            
            variation_files.append({
                'filename': var_filename,
                'midi_file': f"/download/midi/{var_filename}.mid"
            })
        
        return jsonify({
            'success': True,
            'variations': variation_files
        })
        
    except Exception as e:
        logger.error(f"Error generating variations: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/status')
def model_status():
    """Get information about available models."""
    try:
        available_models = music_generator.get_available_models()
        current_model = music_generator.get_current_model()
        
        return jsonify({
            'available_models': available_models,
            'current_model': current_model,
            'models_loaded': len(available_models)
        })
        
    except Exception as e:
        logger.error(f"Error getting model status: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/switch', methods=['POST'])
def switch_model():
    """Switch active model."""
    try:
        data = request.json
        model_type = data.get('model_type')
        
        if not model_type:
            return jsonify({'error': 'model_type required'}), 400
        
        music_generator.switch_model(model_type)
        
        return jsonify({
            'success': True,
            'current_model': music_generator.get_current_model()
        })
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.error(f"Error switching model: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/download/midi/<filename>')
def download_midi(filename):
    """Download generated MIDI file."""
    try:
        file_path = os.path.join(config.GENERATED_MIDI_DIR, filename)
        if os.path.exists(file_path):
            return send_file(file_path, as_attachment=True)
        else:
            return "File not found", 404
    except Exception as e:
        logger.error(f"Error downloading MIDI file: {e}")
        return "Error downloading file", 500

@app.route('/download/audio/<filename>')
def download_audio(filename):
    """Download generated audio file."""
    try:
        file_path = os.path.join(config.GENERATED_AUDIO_DIR, filename)
        if os.path.exists(file_path):
            return send_file(file_path, as_attachment=True)
        else:
            return "File not found", 404
    except Exception as e:
        logger.error(f"Error downloading audio file: {e}")
        return "Error downloading file", 500

@app.route('/api/play/<filename>')
def play_audio(filename):
    """Play audio file."""
    try:
        file_path = os.path.join(config.GENERATED_AUDIO_DIR, filename)
        if os.path.exists(file_path):
            success = audio_utils.play_audio_file(file_path)
            return jsonify({'success': success})
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        logger.error(f"Error playing audio: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/stop')
def stop_audio():
    """Stop audio playback."""
    try:
        audio_utils.stop_audio()
        return jsonify({'success': True})
    except Exception as e:
        logger.error(f"Error stopping audio: {e}")
        return jsonify({'error': str(e)}), 500

@socketio.on('connect')
def handle_connect():
    """Handle client connection."""
    logger.info('Client connected')
    emit('status', {'message': 'Connected to music generation server'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection."""
    logger.info('Client disconnected')

@socketio.on('generate_real_time')
def handle_real_time_generation(data):
    """Handle real-time music generation requests."""
    try:
        if music_generator is None:
            emit('error', {'message': 'No model loaded'})
            return
        
        # Generate a short sequence
        seed = music_generator.get_random_seed(length=10)
        sequence = music_generator.generate_sequence(
            seed_sequence=seed,
            length=20,
            temperature=data.get('temperature', 1.0)
        )
        
        emit('sequence_generated', {
            'sequence': sequence[:10],  # Send first 10 notes
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in real-time generation: {e}")
        emit('error', {'message': str(e)})

if __name__ == '__main__':
    # Music generator is initialized globally
    logger.info(f"Available models: {music_generator.get_available_models()}")
    logger.info(f"Current model: {music_generator.get_current_model()}")
    
    # Run the app
    socketio.run(app, 
                host=config.FLASK_HOST, 
                port=config.FLASK_PORT, 
                debug=config.FLASK_DEBUG)