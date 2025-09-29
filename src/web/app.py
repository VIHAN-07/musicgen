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
from models.music_generator import MusicGenerator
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
music_generator = None
audio_utils = AudioUtils()
generation_in_progress = False

def load_latest_model():
    """Load the latest trained model."""
    global music_generator
    
    try:
        # Find the latest model file
        models_dir = config.MODELS_DIR
        if not os.path.exists(models_dir):
            logger.error(f"Models directory not found: {models_dir}")
            return False
        
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.h5')]
        if not model_files:
            logger.error("No trained models found")
            return False
        
        # Get the latest model
        latest_model = max(model_files, key=lambda x: os.path.getctime(os.path.join(models_dir, x)))
        model_path = os.path.join(models_dir, latest_model)
        
        # Load note mappings
        import pickle
        processed_data_path = os.path.join(config.PROCESSED_DIR, 'processed_sequences.pkl')
        if not os.path.exists(processed_data_path):
            logger.error("Processed data not found. Please train a model first.")
            return False
        
        with open(processed_data_path, 'rb') as f:
            data = pickle.load(f)
        
        note_to_int = data['note_to_int']
        int_to_note = data['int_to_note']
        
        # Initialize generator
        music_generator = MusicGenerator(
            model_path=model_path,
            note_to_int=note_to_int,
            int_to_note=int_to_note,
            sequence_length=config.SEQUENCE_LENGTH
        )
        
        logger.info(f"Loaded model: {latest_model}")
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False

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
    
    if music_generator is None:
        if not load_latest_model():
            return jsonify({'error': 'No trained model available'}), 500
    
    try:
        generation_in_progress = True
        
        # Get parameters from request
        data = request.json
        genre = data.get('genre', 'classical')
        tempo = int(data.get('tempo', 120))
        key = data.get('key', 'C')
        duration = int(data.get('duration', 30))
        temperature = float(data.get('temperature', 1.0))
        use_seed = data.get('use_seed', False)
        seed_notes = data.get('seed_notes', [])
        
        # Calculate sequence length from duration and tempo
        quarter_notes_per_second = tempo / 60.0
        time_step = 0.25  # quarter note steps
        sequence_length = int(duration * quarter_notes_per_second / time_step)
        
        logger.info(f"Generating music: genre={genre}, tempo={tempo}, key={key}, duration={duration}s")
        
        # Generate seed sequence if not provided
        if use_seed and seed_notes:
            seed_sequence = seed_notes
        else:
            seed_sequence = music_generator.get_random_seed(length=config.SEQUENCE_LENGTH)
        
        # Generate music with genre style
        generated_sequence = music_generator.generate_with_genre_style(
            seed_sequence=seed_sequence,
            genre=genre,
            length=sequence_length,
            temperature=temperature
        )
        
        # Apply key constraint
        if key != 'C':
            generated_sequence = music_generator._transpose_to_key(generated_sequence, key)
        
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
                'temperature': temperature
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
    if music_generator is None:
        if not load_latest_model():
            return jsonify({'error': 'No trained model available'}), 500
    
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
        models_dir = config.MODELS_DIR
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.h5')] if os.path.exists(models_dir) else []
        
        model_info = []
        for model_file in model_files:
            model_path = os.path.join(models_dir, model_file)
            stats = os.stat(model_path)
            model_info.append({
                'filename': model_file,
                'size': stats.st_size,
                'created': datetime.fromtimestamp(stats.st_ctime).isoformat(),
                'modified': datetime.fromtimestamp(stats.st_mtime).isoformat()
            })
        
        return jsonify({
            'models_available': len(model_files),
            'models': model_info,
            'current_model_loaded': music_generator is not None
        })
        
    except Exception as e:
        logger.error(f"Error getting model status: {e}")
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
    # Try to load model on startup
    load_latest_model()
    
    # Run the app
    socketio.run(app, 
                host=config.FLASK_HOST, 
                port=config.FLASK_PORT, 
                debug=config.FLASK_DEBUG)