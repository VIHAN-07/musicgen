import os

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MIDI_DIR = os.path.join(DATA_DIR, 'midi_files')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models', 'saved_models')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
GENERATED_MIDI_DIR = os.path.join(OUTPUTS_DIR, 'generated_midi')
GENERATED_AUDIO_DIR = os.path.join(OUTPUTS_DIR, 'generated_audio')

# Create directories if they don't exist
for directory in [MIDI_DIR, PROCESSED_DIR, MODELS_DIR, GENERATED_MIDI_DIR, GENERATED_AUDIO_DIR]:
    os.makedirs(directory, exist_ok=True)

# Model parameters
SEQUENCE_LENGTH = 50  # Length of input sequences for training
VOCABULARY_SIZE = 128  # MIDI note range (0-127)
EMBEDDING_DIM = 256
LSTM_UNITS = 512
DROPOUT_RATE = 0.3
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001

# Music generation parameters
DEFAULT_TEMPO = 120
DEFAULT_KEY = 'C'
DEFAULT_DURATION = 30  # seconds
MIN_NOTE = 21  # A0
MAX_NOTE = 108  # C8

# Web application settings
FLASK_HOST = '0.0.0.0'
FLASK_PORT = 5000
FLASK_DEBUG = True

# Audio settings
SAMPLE_RATE = 22050
AUDIO_FORMAT = 'wav'

# Genres and their characteristics
GENRE_MAPPINGS = {
    'classical': {
        'tempo_range': (60, 140),
        'common_keys': ['C', 'G', 'D', 'A', 'F', 'Bb', 'Eb'],
        'complexity': 'high'
    },
    'jazz': {
        'tempo_range': (80, 180),
        'common_keys': ['C', 'F', 'Bb', 'Eb', 'Ab', 'Db', 'Gb'],
        'complexity': 'high'
    },
    'pop': {
        'tempo_range': (90, 140),
        'common_keys': ['C', 'G', 'D', 'A', 'E', 'F'],
        'complexity': 'medium'
    },
    'electronic': {
        'tempo_range': (110, 150),
        'common_keys': ['C', 'F#', 'Bb', 'Eb'],
        'complexity': 'medium'
    },
    'ambient': {
        'tempo_range': (60, 100),
        'common_keys': ['C', 'F', 'G', 'D'],
        'complexity': 'low'
    }
}