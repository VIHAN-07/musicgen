import pretty_midi
import numpy as np
import os
from typing import List, Dict, Optional, Tuple
import music21
from music21 import stream, note, chord, duration, tempo, key, meter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MusicUtils:
    """
    Utility functions for music processing and conversion.
    """
    
    @staticmethod
    def sequence_to_midi(sequence: List[str], output_path: str, 
                        tempo_bpm: int = 120, time_step: float = 0.25) -> bool:
        """
        Convert a note sequence to a MIDI file.
        
        Args:
            sequence: List of note strings
            output_path: Path to save MIDI file
            tempo_bpm: Tempo in beats per minute
            time_step: Time step between notes in quarter notes
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create a new MIDI object
            midi = pretty_midi.PrettyMIDI(initial_tempo=tempo_bpm)
            
            # Create an instrument (piano)
            instrument = pretty_midi.Instrument(program=0, name='Piano')
            
            current_time = 0.0
            
            for note_event in sequence:
                if note_event == 'REST':
                    current_time += time_step * (60.0 / tempo_bpm)  # Convert to seconds
                    continue
                
                # Handle single notes and chords
                if '_' in note_event:
                    # Chord - multiple notes
                    note_numbers = []
                    for note_str in note_event.split('_'):
                        try:
                            note_numbers.append(int(note_str))
                        except ValueError:
                            continue
                else:
                    # Single note
                    try:
                        note_numbers = [int(note_event)]
                    except ValueError:
                        current_time += time_step * (60.0 / tempo_bpm)
                        continue
                
                # Add notes to instrument
                note_duration = time_step * (60.0 / tempo_bpm)
                for note_number in note_numbers:
                    if 21 <= note_number <= 108:  # Valid MIDI range
                        midi_note = pretty_midi.Note(
                            velocity=80,
                            pitch=note_number,
                            start=current_time,
                            end=current_time + note_duration
                        )
                        instrument.notes.append(midi_note)
                
                current_time += note_duration
            
            # Add instrument to MIDI
            midi.instruments.append(instrument)
            
            # Save MIDI file
            midi.write(output_path)
            logger.info(f"MIDI file saved to: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error converting sequence to MIDI: {e}")
            return False
    
    @staticmethod
    def sequence_to_music21_stream(sequence: List[str], tempo_bpm: int = 120,
                                 time_signature: str = '4/4') -> stream.Stream:
        """
        Convert a note sequence to a music21 Stream object.
        
        Args:
            sequence: List of note strings
            tempo_bpm: Tempo in beats per minute
            time_signature: Time signature
            
        Returns:
            music21 Stream object
        """
        score = stream.Stream()
        
        # Add tempo and time signature
        score.append(tempo.TempoIndication(number=tempo_bpm))
        score.append(meter.TimeSignature(time_signature))
        
        for note_event in sequence:
            if note_event == 'REST':
                rest = note.Rest(quarterLength=0.25)
                score.append(rest)
            elif '_' in note_event:
                # Chord
                note_numbers = []
                for note_str in note_event.split('_'):
                    try:
                        note_numbers.append(int(note_str))
                    except ValueError:
                        continue
                
                if note_numbers:
                    # Create chord from MIDI numbers
                    pitches = [note.Note(midi=n).pitch for n in note_numbers 
                              if 21 <= n <= 108]
                    if pitches:
                        chord_obj = chord.Chord(pitches, quarterLength=0.25)
                        score.append(chord_obj)
                    else:
                        score.append(note.Rest(quarterLength=0.25))
                else:
                    score.append(note.Rest(quarterLength=0.25))
            else:
                # Single note
                try:
                    note_number = int(note_event)
                    if 21 <= note_number <= 108:
                        note_obj = note.Note(midi=note_number, quarterLength=0.25)
                        score.append(note_obj)
                    else:
                        score.append(note.Rest(quarterLength=0.25))
                except ValueError:
                    score.append(note.Rest(quarterLength=0.25))
        
        return score
    
    @staticmethod
    def analyze_key(sequence: List[str]) -> str:
        """
        Analyze the musical key of a sequence.
        
        Args:
            sequence: List of note strings
            
        Returns:
            Estimated key as string
        """
        try:
            # Convert to music21 stream
            score = MusicUtils.sequence_to_music21_stream(sequence)
            
            # Analyze key
            key_analysis = score.analyze('key')
            return str(key_analysis)
            
        except Exception as e:
            logger.warning(f"Could not analyze key: {e}")
            return "C major"
    
    @staticmethod
    def get_note_statistics(sequence: List[str]) -> Dict:
        """
        Get statistics about notes in a sequence.
        
        Args:
            sequence: List of note strings
            
        Returns:
            Dictionary with note statistics
        """
        note_counts = {}
        total_notes = 0
        total_rests = 0
        
        for note_event in sequence:
            if note_event == 'REST':
                total_rests += 1
            else:
                total_notes += 1
                if '_' in note_event:
                    # Chord
                    for note_str in note_event.split('_'):
                        note_counts[note_str] = note_counts.get(note_str, 0) + 1
                else:
                    # Single note
                    note_counts[note_event] = note_counts.get(note_event, 0) + 1
        
        # Convert MIDI numbers to note names for display
        note_names = {}
        for midi_str, count in note_counts.items():
            try:
                midi_num = int(midi_str)
                note_obj = note.Note(midi=midi_num)
                note_names[note_obj.name] = note_names.get(note_obj.name, 0) + count
            except:
                note_names[midi_str] = count
        
        return {
            'total_events': len(sequence),
            'total_notes': total_notes,
            'total_rests': total_rests,
            'unique_notes': len(note_counts),
            'note_counts': note_counts,
            'note_names': note_names,
            'most_common_notes': sorted(note_names.items(), 
                                       key=lambda x: x[1], reverse=True)[:10]
        }
    
    @staticmethod
    def transpose_sequence(sequence: List[str], semitones: int) -> List[str]:
        """
        Transpose a sequence by a number of semitones.
        
        Args:
            sequence: Original sequence
            semitones: Number of semitones to transpose (positive = up, negative = down)
            
        Returns:
            Transposed sequence
        """
        transposed = []
        
        for note_event in sequence:
            if note_event == 'REST':
                transposed.append('REST')
            elif '_' in note_event:
                # Chord
                transposed_notes = []
                for note_str in note_event.split('_'):
                    try:
                        note_num = int(note_str)
                        new_note = note_num + semitones
                        if 21 <= new_note <= 108:
                            transposed_notes.append(str(new_note))
                    except ValueError:
                        continue
                
                if transposed_notes:
                    transposed.append('_'.join(transposed_notes))
                else:
                    transposed.append('REST')
            else:
                # Single note
                try:
                    note_num = int(note_event)
                    new_note = note_num + semitones
                    if 21 <= new_note <= 108:
                        transposed.append(str(new_note))
                    else:
                        transposed.append('REST')
                except ValueError:
                    transposed.append(note_event)
        
        return transposed
    
    @staticmethod
    def filter_by_range(sequence: List[str], min_note: int = 21, max_note: int = 108) -> List[str]:
        """
        Filter sequence to keep only notes within a specified range.
        
        Args:
            sequence: Original sequence
            min_note: Minimum MIDI note number
            max_note: Maximum MIDI note number
            
        Returns:
            Filtered sequence
        """
        filtered = []
        
        for note_event in sequence:
            if note_event == 'REST':
                filtered.append('REST')
            elif '_' in note_event:
                # Chord
                valid_notes = []
                for note_str in note_event.split('_'):
                    try:
                        note_num = int(note_str)
                        if min_note <= note_num <= max_note:
                            valid_notes.append(note_str)
                    except ValueError:
                        continue
                
                if valid_notes:
                    filtered.append('_'.join(valid_notes))
                else:
                    filtered.append('REST')
            else:
                # Single note
                try:
                    note_num = int(note_event)
                    if min_note <= note_num <= max_note:
                        filtered.append(note_event)
                    else:
                        filtered.append('REST')
                except ValueError:
                    filtered.append('REST')
        
        return filtered
    
    @staticmethod
    def calculate_duration(sequence: List[str], time_step: float = 0.25, tempo_bpm: int = 120) -> float:
        """
        Calculate the duration of a sequence in seconds.
        
        Args:
            sequence: Note sequence
            time_step: Time step in quarter notes
            tempo_bpm: Tempo in beats per minute
            
        Returns:
            Duration in seconds
        """
        quarter_notes = len(sequence) * time_step
        seconds_per_quarter = 60.0 / tempo_bpm
        return quarter_notes * seconds_per_quarter
    
    @staticmethod
    def create_accompaniment(melody: List[str], style: str = 'simple') -> List[str]:
        """
        Create a simple accompaniment for a melody.
        
        Args:
            melody: Melody sequence
            style: Style of accompaniment ('simple', 'arpeggiated', 'chordal')
            
        Returns:
            Accompaniment sequence
        """
        accompaniment = []
        
        # Simple chord progression patterns
        chord_patterns = {
            'C': ['60', '64', '67'],  # C major
            'F': ['65', '69', '72'],  # F major
            'G': ['67', '71', '74'],  # G major
            'Am': ['57', '60', '64'], # A minor
        }
        
        progression = ['C', 'F', 'G', 'C']  # Simple I-IV-V-I
        
        for i, note_event in enumerate(melody):
            chord_index = (i // 4) % len(progression)
            chord_name = progression[chord_index]
            chord_notes = chord_patterns.get(chord_name, chord_patterns['C'])
            
            if style == 'simple':
                # Play root note
                accompaniment.append(chord_notes[0])
            elif style == 'chordal':
                # Play full chord
                accompaniment.append('_'.join(chord_notes))
            elif style == 'arpeggiated':
                # Arpeggiate chord notes
                note_index = i % len(chord_notes)
                accompaniment.append(chord_notes[note_index])
            else:
                accompaniment.append('REST')
        
        return accompaniment