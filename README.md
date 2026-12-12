# AI Music Generation Project

> **Research audit (2026-12-12):** [Corrected report](docs/research_documentation.md) · [Reproduction commands and raw evidence](audit/REPORT.md). The repository contains no real training corpus, and the original hybrid superiority/quality claims are unsupported. Legacy demos and shipped LSTM weights are not the verified hybrid experiment.

A machine learning project that generates music based on user input using neural networks. Users can specify parameters like genre, tempo, key, and mood to generate unique musical compositions.

## Features

- **User Input Interface**: Web-based UI for specifying music parameters
- **Neural Network Models**: LSTM-based architecture for sequence generation
- **Multiple Output Formats**: Generate MIDI files and audio playback
- **Customizable Parameters**: Control genre, tempo, key, duration, and complexity
- **Real-time Generation**: Generate music in real-time based on user preferences

## Project Structure

```
musicgn/
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── lstm_model.py
│   │   └── music_generator.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── midi_processor.py
│   │   └── data_loader.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── music_utils.py
│   │   └── audio_utils.py
│   ├── web/
│   │   ├── __init__.py
│   │   ├── app.py
│   │   └── routes.py
│   ├── train.py
│   └── generate.py
├── data/
│   ├── midi_files/
│   └── processed/
├── models/
│   └── saved_models/
├── outputs/
│   ├── generated_midi/
│   └── generated_audio/
├── static/
│   ├── css/
│   ├── js/
│   └── audio/
├── templates/
│   └── index.html
├── requirements.txt
├── config.py
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone <repository_url>
cd musicgn
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download sample MIDI files to the `data/midi_files/` directory for training

## Usage

### Training the Model

1. Place MIDI files in `data/midi_files/`
2. Run the training script:
```bash
python src/train.py
```

### Generating Music

#### Web Interface
```bash
python src/web/app.py
```
Then open http://localhost:5000 in your browser

#### Command Line
```bash
python src/generate.py --genre classical --tempo 120 --key C --duration 30
```

## Process flow diagrams

For an overview of how training, inference, and the web UI connect, see:
- docs/process_flow.md (Mermaid diagrams rendered on GitHub)
- docs/process_flow.txt (ASCII diagram and a Mermaid snippet)

GitHub supports Mermaid in Markdown out of the box. Open `docs/process_flow.md` directly in GitHub to view the rendered diagrams. For local preview in VS Code, install the "Markdown Preview Mermaid Support" extension.

Quick render test (should display a tiny diagram below on GitHub):

```mermaid
flowchart LR
	A[Start] --> B[Render OK]
```

## Model Architecture

The project uses an LSTM (Long Short-Term Memory) neural network to learn musical patterns and generate new sequences. The model processes MIDI data as sequences of notes with timing information.

## Configuration

Edit `config.py` to adjust model parameters, file paths, and generation settings.

## Contributing

1. Fork the repositoryi am
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License.