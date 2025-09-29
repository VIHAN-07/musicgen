#!/usr/bin/env python3
"""
Setup script to verify installation and prepare the environment.
"""

import os
import sys
import subprocess
import importlib
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        logger.error("Python 3.8 or higher is required")
        return False
    
    logger.info(f"Python version: {sys.version}")
    return True

def check_dependencies():
    """Check if all required dependencies are installed."""
    required_packages = [
        'tensorflow',
        'numpy',
        'pretty_midi',
        'mido',
        'flask',
        'music21',
        'matplotlib',
        'seaborn',
        'scikit-learn',
        'pandas',
        'librosa',
        'soundfile',
        'pygame'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            logger.info(f"✓ {package}")
        except ImportError:
            logger.warning(f"✗ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"Missing packages: {', '.join(missing_packages)}")
        logger.info("Install them with: pip install -r requirements.txt")
        return False
    
    logger.info("All dependencies are installed!")
    return True

def create_directories():
    """Create necessary directories."""
    directories = [
        'data/midi_files',
        'data/processed',
        'models/saved_models',
        'outputs/generated_midi',
        'outputs/generated_audio',
        'static/css',
        'static/js',
        'static/audio'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Created directory: {directory}")
    
    return True

def create_sample_files():
    """Create sample configuration and data files."""
    
    # Create .gitignore
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
.venv/
pip-log.txt
pip-delete-this-directory.txt
.tox/
.coverage
.pytest_cache/
.cache

# Model files
models/saved_models/*.h5
models/saved_models/*.pkl

# Data files
data/midi_files/*.mid
data/midi_files/*.midi
data/processed/*.pkl

# Generated files
outputs/generated_midi/*.mid
outputs/generated_audio/*.wav
outputs/generated_audio/*.mp3

# Logs
*.log

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Jupyter Notebook
.ipynb_checkpoints

# Environment variables
.env
"""
    
    with open('.gitignore', 'w') as f:
        f.write(gitignore_content)
    
    logger.info("Created .gitignore file")
    
    # Create sample MIDI info file
    sample_info = """# Sample MIDI Files

To train the model, you'll need MIDI files. Here are some good sources for free MIDI files:

## Classical Music
- https://www.classicalarchives.com/
- https://imslp.org/ (International Music Score Library Project)
- https://musescore.com/

## General MIDI
- https://freemidi.org/
- https://www.midiworld.com/
- https://bitmidi.com/

## Instructions
1. Download MIDI files (.mid or .midi extension)
2. Place them in this directory (data/midi_files/)
3. Run preprocessing: `python src/train.py --preprocess`
4. Train the model: `python src/train.py --train`

## Recommendations
- Use at least 50-100 MIDI files for good results
- Include variety in musical styles if you want a versatile model
- Ensure files are high quality (not corrupted)
- Classical piano music often works well for training
"""
    
    with open('data/midi_files/README.md', 'w') as f:
        f.write(sample_info)
    
    logger.info("Created sample files")
    
    return True

def test_tensorflow():
    """Test TensorFlow installation."""
    try:
        import tensorflow as tf
        logger.info(f"TensorFlow version: {tf.__version__}")
        
        # Test GPU availability
        if tf.config.list_physical_devices('GPU'):
            logger.info("GPU support detected!")
        else:
            logger.info("No GPU detected, using CPU")
        
        # Test basic operation
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
        _ = tf.matmul(a, b)  # Test matrix multiplication
        logger.info("TensorFlow basic operation test: PASSED")
        
        return True
        
    except Exception as e:
        logger.error(f"TensorFlow test failed: {e}")
        return False

def test_audio_libraries():
    """Test audio processing libraries."""
    try:
        import pretty_midi
        import pygame
        import librosa
        
        # Test pygame mixer init
        pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
        pygame.mixer.init()
        pygame.mixer.quit()
        
        logger.info("Audio libraries test: PASSED")
        return True
        
    except Exception as e:
        logger.error(f"Audio libraries test failed: {e}")
        logger.warning("Audio playback may not work properly")
        return False

def run_basic_tests():
    """Run basic functionality tests."""
    logger.info("Running basic tests...")
    
    tests_passed = 0
    total_tests = 0
    
    # Test imports
    total_tests += 1
    try:
        from src.preprocessing.midi_processor import MidiProcessor
        from src.models.lstm_model import MusicLSTM
        from src.utils.music_utils import MusicUtils
        logger.info("✓ Module imports test passed")
        tests_passed += 1
    except Exception as e:
        logger.error(f"✗ Module imports test failed: {e}")
    
    # Test configuration
    total_tests += 1
    try:
        import config
        assert hasattr(config, 'SEQUENCE_LENGTH')
        assert hasattr(config, 'VOCABULARY_SIZE')
        logger.info("✓ Configuration test passed")
        tests_passed += 1
    except Exception as e:
        logger.error(f"✗ Configuration test failed: {e}")
    
    logger.info(f"Basic tests: {tests_passed}/{total_tests} passed")
    return tests_passed == total_tests

def main():
    """Main setup function."""
    logger.info("Starting AI Music Generator setup...")
    
    all_checks_passed = True
    
    # Check Python version
    if not check_python_version():
        all_checks_passed = False
    
    # Check dependencies
    if not check_dependencies():
        all_checks_passed = False
    
    # Create directories
    if not create_directories():
        all_checks_passed = False
    
    # Create sample files
    if not create_sample_files():
        all_checks_passed = False
    
    # Test TensorFlow
    if not test_tensorflow():
        all_checks_passed = False
    
    # Test audio libraries
    test_audio_libraries()  # Non-critical
    
    # Run basic tests
    if not run_basic_tests():
        logger.warning("Some basic tests failed, but setup can continue")
    
    if all_checks_passed:
        logger.info("✅ Setup completed successfully!")
        print("\n" + "="*50)
        print("🎵 AI Music Generator Setup Complete! 🎵")
        print("="*50)
        print("\nNext steps:")
        print("1. Add MIDI files to data/midi_files/")
        print("2. Run: python src/train.py --preprocess --train")
        print("3. Start web interface: python src/web/app.py")
        print("\nFor detailed instructions, see QUICKSTART.md")
    else:
        logger.error("❌ Setup failed. Please check the errors above.")
        sys.exit(1)

if __name__ == "__main__":
    main()