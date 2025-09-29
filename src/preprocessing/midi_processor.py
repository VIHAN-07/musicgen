import pretty_midi
import numpy as np
import os
import pickle
from typing import List, Tuple, Dict, Optional
import music21
from music21 import stream, note, chord, duration, tempo, key, meter
import mido
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MidiProcessor:
    """
    Processes MIDI files for machine learning training.
    Extracts notes, timing, and other musical features.
    """
    
    def __init__(self, min_note: int = 21, max_note: int = 108):
        self.min_note = min_note
        self.max_note = max_note
        self.note_to_int = {}
        self.int_to_note = {}
        self.setup_note_mappings()
        
    def setup_note_mappings(self):
        """Create mappings between notes and integers."""
        notes = []
        
        # Add individual notes (0-127 MIDI range)
        for i in range(128):
            notes.append(str(i))
        
        # Add rest token
        notes.append('REST')
        
        # Create bidirectional mappings
        self.note_to_int = {note: i for i, note in enumerate(notes)}
        self.int_to_note = {i: note for i, note in enumerate(notes)}
        
        logger.info(f"Created note mappings with {len(notes)} unique elements")
    
    def extract_notes_from_midi(self, file_path: str) -> List[Dict]:
        """
        Extract notes and timing information from a MIDI file.
        
        Args:
            file_path: Path to the MIDI file
            
        Returns:
            List of note dictionaries with timing and pitch information
        """
        try:
            # Load MIDI file using pretty_midi
            midi_data = pretty_midi.PrettyMIDI(file_path)
            notes = []
            
            # Process each instrument
            for instrument in midi_data.instruments:
                if instrument.is_drum:
                    continue  # Skip drum tracks for now
                    
                for note in instrument.notes:
                    # Filter notes within our range
                    if self.min_note <= note.pitch <= self.max_note:
                        notes.append({
                            'pitch': note.pitch,
                            'start': note.start,
                            'end': note.end,
                            'velocity': note.velocity,
                            'duration': note.end - note.start
                        })
            
            # Sort notes by start time
            notes.sort(key=lambda x: x['start'])
            
            return notes
            
        except Exception as e:
            logger.error(f"Error processing {file_path}: {str(e)}")
            return []
    
    def extract_notes_music21(self, file_path: str) -> List[Dict]:
        """
        Alternative method using music21 for more detailed musical analysis.
        
        Args:
            file_path: Path to the MIDI file
            
        Returns:
            List of note dictionaries with musical context
        """
        try:
            score = music21.converter.parse(file_path)
            notes = []
            current_offset = 0
            
            # Flatten the score to get all notes in chronological order
            flat_score = score.flat
            
            for element in flat_score:
                if isinstance(element, note.Note):
                    notes.append({
                        'pitch': element.pitch.midi,
                        'offset': float(element.offset),
                        'duration': float(element.duration.quarterLength),
                        'velocity': 80,  # Default velocity
                        'name': element.pitch.name
                    })
                elif isinstance(element, chord.Chord):
                    # Handle chords by adding each note
                    for chord_note in element.pitches:
                        notes.append({
                            'pitch': chord_note.midi,
                            'offset': float(element.offset),
                            'duration': float(element.duration.quarterLength),
                            'velocity': 80,
                            'name': chord_note.name
                        })
            
            return notes
            
        except Exception as e:
            logger.error(f"Error processing {file_path} with music21: {str(e)}")
            return []
    
    def notes_to_sequence(self, notes: List[Dict], time_step: float = 0.25) -> List[str]:
        """
        Convert notes to a sequence of note events with timing.
        
        Args:
            notes: List of note dictionaries
            time_step: Time resolution in quarter notes
            
        Returns:
            Sequence of note events as strings
        """
        if not notes:
            return []
        
        # Find the total duration
        max_time = max(note['offset'] + note['duration'] for note in notes if 'offset' in note)
        if max_time == 0:
            max_time = max(note['end'] for note in notes if 'end' in note)
        
        # Create time grid
        time_steps = np.arange(0, max_time + time_step, time_step)
        sequence = []
        
        for time_point in time_steps:
            active_notes = []
            
            for note in notes:
                start_time = note.get('offset', note.get('start', 0))
                end_time = start_time + note.get('duration', note.get('end', 0) - note.get('start', 0))
                
                if start_time <= time_point < end_time:
                    active_notes.append(str(note['pitch']))
            
            if active_notes:
                # Sort notes and join with underscore for chords
                active_notes.sort()
                sequence.append('_'.join(active_notes))
            else:
                sequence.append('REST')
        
        return sequence
    
    def process_midi_file(self, file_path: str) -> Tuple[List[str], Dict]:
        """
        Process a single MIDI file and extract sequence data.
        
        Args:
            file_path: Path to the MIDI file
            
        Returns:
            Tuple of (note sequence, metadata)
        """
        logger.info(f"Processing {file_path}")
        
        # Try pretty_midi first, fallback to music21
        notes = self.extract_notes_from_midi(file_path)
        if not notes:
            notes = self.extract_notes_music21(file_path)
        
        if not notes:
            logger.warning(f"No notes extracted from {file_path}")
            return [], {}
        
        sequence = self.notes_to_sequence(notes)
        
        # Extract metadata
        metadata = {
            'file_path': file_path,
            'note_count': len(notes),
            'sequence_length': len(sequence),
            'unique_pitches': len(set(note['pitch'] for note in notes)),
            'duration': max(note.get('offset', note.get('end', 0)) + 
                           note.get('duration', 0) for note in notes)
        }
        
        return sequence, metadata
    
    def process_directory(self, directory: str) -> Tuple[List[List[str]], List[Dict]]:
        """
        Process all MIDI files in a directory.
        
        Args:
            directory: Path to directory containing MIDI files
            
        Returns:
            Tuple of (list of sequences, list of metadata)
        """
        sequences = []
        metadata_list = []
        
        midi_extensions = ['.mid', '.midi', '.MID', '.MIDI']
        
        for root, dirs, files in os.walk(directory):
            for file in files:
                if any(file.endswith(ext) for ext in midi_extensions):
                    file_path = os.path.join(root, file)
                    sequence, metadata = self.process_midi_file(file_path)
                    
                    if sequence:  # Only add if we got valid data
                        sequences.append(sequence)
                        metadata_list.append(metadata)
        
        logger.info(f"Processed {len(sequences)} MIDI files successfully")
        return sequences, metadata_list
    
    def save_processed_data(self, sequences: List[List[str]], metadata: List[Dict], 
                          output_path: str):
        """
        Save processed sequences and metadata to disk.
        
        Args:
            sequences: List of note sequences
            metadata: List of metadata dictionaries
            output_path: Path to save the processed data
        """
        data = {
            'sequences': sequences,
            'metadata': metadata,
            'note_to_int': self.note_to_int,
            'int_to_note': self.int_to_note,
            'vocab_size': len(self.note_to_int)
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"Saved processed data to {output_path}")
    
    def load_processed_data(self, input_path: str) -> Dict:
        """
        Load processed sequences and metadata from disk.
        
        Args:
            input_path: Path to the processed data file
            
        Returns:
            Dictionary containing sequences, metadata, and mappings
        """
        with open(input_path, 'rb') as f:
            data = pickle.load(f)
        
        # Update mappings
        self.note_to_int = data['note_to_int']
        self.int_to_note = data['int_to_note']
        
        logger.info(f"Loaded processed data from {input_path}")
        return data