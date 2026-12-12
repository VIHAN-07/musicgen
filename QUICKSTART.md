# Quick Start Guide

> Historical application demo instructions, not a research protocol. Use [audit/REPORT.md](audit/REPORT.md) for reproducible experiments.

This guide will help you get started with the AI Music Generator quickly.

## Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) MIDI files for training

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify installation:**
   ```bash
   python -c "import tensorflow, pretty_midi, flask; print('All dependencies installed successfully!')"
   ```

## Quick Start

### Option 1: Use Pre-trained Model (if available)

If you have a pre-trained model, place it in the `models/saved_models/` directory.

### Option 2: Train Your Own Model

1. **Add training data:**
   - Place MIDI files in `data/midi_files/`
   - You can find free MIDI files at:
     - [FreeMidi.org](https://freemidi.org)
     - [Classical Music Archives](http://www.classicalarchives.com)
     - [MuseScore](https://musescore.com)

2. **Preprocess and train:**
   ```bash
   # Preprocess MIDI files
   python src/train.py --preprocess --augment
   
   # Train the model (this may take several hours)
   python src/train.py --train --model_type lstm --architecture simple --epochs 50
   ```

3. **Monitor training:**
   - Watch the console output for loss and accuracy metrics
   - Training plots will be saved in `models/saved_models/`

## Generating Music

### Web Interface (Recommended)

1. **Start the web server:**
   ```bash
   python src/web/app.py
   ```

2. **Open your browser:**
   - Go to http://localhost:5000
   - Use the intuitive interface to generate music

### Command Line Interface

```bash
# Basic generation
python src/generate.py --genre classical --tempo 120 --duration 30

# Advanced generation with custom parameters
python src/generate.py --genre jazz --tempo 140 --key F --duration 60 --temperature 1.2 --audio --stats

# Generate variations
python src/generate.py --genre pop --variations 3 --output my_song
```

## Understanding Parameters

- **Genre**: Musical style (classical, jazz, pop, electronic, ambient)
- **Tempo**: Speed in beats per minute (60-180 typical range)
- **Key**: Musical key (C, G, D, A, E, F, Bb, Eb, Ab)
- **Duration**: Length in seconds
- **Temperature**: Creativity level (0.5 = conservative, 2.0 = very creative)

## Tips for Better Results

1. **Training Data Quality:**
   - Use high-quality MIDI files
   - Include diverse musical styles
   - Aim for at least 100 MIDI files

2. **Model Training:**
   - Start with simple architecture
   - Use data augmentation for small datasets
   - Monitor validation loss to avoid overfitting

3. **Generation:**
   - Lower temperature for classical/structured music
   - Higher temperature for experimental/ambient music
   - Use appropriate key for the desired mood

## Troubleshooting

### Common Issues

1. **"No trained models found"**
   - Train a model first using the training instructions above

2. **"Processed data not found"**
   - Run preprocessing: `python src/train.py --preprocess`

3. **Poor quality output**
   - Train for more epochs
   - Use more/better training data
   - Adjust temperature parameter

4. **Audio generation fails**
   - Install fluidsynth: `pip install pyfluidsynth`
   - Check that pretty_midi is properly installed

### Performance Tips

- **For faster training:** Use GPU with TensorFlow GPU support
- **For web interface:** Consider using a reverse proxy like nginx for production
- **For large datasets:** Increase batch size if you have enough memory

## File Locations

- **Generated MIDI files:** `outputs/generated_midi/`
- **Generated audio files:** `outputs/generated_audio/`
- **Trained models:** `models/saved_models/`
- **Training data:** `data/midi_files/`
- **Processed data:** `data/processed/`

## Next Steps

1. Experiment with different genres and parameters
2. Try the variation generation feature
3. Use your own MIDI files for training
4. Customize the model architecture for your needs

For detailed documentation, see the main README.md file.