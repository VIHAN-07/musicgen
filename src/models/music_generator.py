import numpy as np
import tensorflow as tf
from typing import List, Dict, Optional, Tuple
import random
import logging
from .lstm_model import MusicLSTM, MusicGRU

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MusicGenerator:
    """
    Main class for generating music using trained models.
    Handles different generation strategies and post-processing.
    """
    
    def __init__(self, model_path: str, note_to_int: Dict[str, int], 
                 int_to_note: Dict[int, str], sequence_length: int = 50):
        self.model_path = model_path
        self.note_to_int = note_to_int
        self.int_to_note = int_to_note
        self.sequence_length = sequence_length
        self.vocab_size = len(note_to_int)
        
        # Load the trained model
        self.model = tf.keras.models.load_model(model_path)
        logger.info(f"Loaded model from {model_path}")
        
    def generate_sequence(self, seed_sequence: List[str], length: int = 100,
                         temperature: float = 1.0, strategy: str = 'sampling') -> List[str]:
        """
        Generate a new music sequence from a seed sequence.
        
        Args:
            seed_sequence: Initial sequence to start generation
            length: Length of sequence to generate
            temperature: Controls randomness (higher = more random)
            strategy: Generation strategy ('sampling', 'greedy', 'top_k', 'nucleus')
            
        Returns:
            Generated sequence as list of note strings
        """
        # Convert seed sequence to integers
        seed_ints = []
        for note in seed_sequence[-self.sequence_length:]:
            if note in self.note_to_int:
                seed_ints.append(self.note_to_int[note])
            else:
                seed_ints.append(self.note_to_int.get('REST', 0))
        
        # Pad sequence if too short
        while len(seed_ints) < self.sequence_length:
            seed_ints.insert(0, self.note_to_int.get('REST', 0))
        
        generated = seed_ints.copy()
        
        for _ in range(length):
            # Prepare input sequence
            input_seq = np.array([generated[-self.sequence_length:]])
            
            # Predict next note
            predictions = self.model.predict(input_seq, verbose=0)[0]
            
            # Apply temperature
            predictions = np.log(predictions + 1e-8) / temperature
            predictions = tf.nn.softmax(predictions).numpy()
            
            # Select next note based on strategy
            if strategy == 'greedy':
                next_note = np.argmax(predictions)
            elif strategy == 'sampling':
                next_note = np.random.choice(len(predictions), p=predictions)
            elif strategy == 'top_k':
                next_note = self._top_k_sampling(predictions, k=10)
            elif strategy == 'nucleus':
                next_note = self._nucleus_sampling(predictions, p=0.9)
            else:
                next_note = np.random.choice(len(predictions), p=predictions)
            
            generated.append(next_note)
        
        # Convert back to note strings
        generated_notes = []
        for note_int in generated[-length:]:
            if note_int in self.int_to_note:
                generated_notes.append(self.int_to_note[note_int])
            else:
                generated_notes.append('REST')
        
        return generated_notes
    
    def _top_k_sampling(self, predictions: np.ndarray, k: int = 10) -> int:
        """
        Sample from top-k most likely notes.
        
        Args:
            predictions: Probability distribution over notes
            k: Number of top predictions to consider
            
        Returns:
            Selected note index
        """
        top_k_indices = np.argsort(predictions)[-k:]
        top_k_probs = predictions[top_k_indices]
        top_k_probs = top_k_probs / np.sum(top_k_probs)
        
        selected_idx = np.random.choice(len(top_k_indices), p=top_k_probs)
        return top_k_indices[selected_idx]
    
    def _nucleus_sampling(self, predictions: np.ndarray, p: float = 0.9) -> int:
        """
        Nucleus (top-p) sampling.
        
        Args:
            predictions: Probability distribution over notes
            p: Cumulative probability threshold
            
        Returns:
            Selected note index
        """
        sorted_indices = np.argsort(predictions)[::-1]
        sorted_probs = predictions[sorted_indices]
        cumulative_probs = np.cumsum(sorted_probs)
        
        # Find cutoff index
        cutoff_idx = np.searchsorted(cumulative_probs, p) + 1
        nucleus_indices = sorted_indices[:cutoff_idx]
        nucleus_probs = predictions[nucleus_indices]
        nucleus_probs = nucleus_probs / np.sum(nucleus_probs)
        
        selected_idx = np.random.choice(len(nucleus_indices), p=nucleus_probs)
        return nucleus_indices[selected_idx]
    
    def generate_with_constraints(self, seed_sequence: List[str], length: int = 100,
                                temperature: float = 1.0, key: str = 'C',
                                tempo_constraint: bool = False) -> List[str]:
        """
        Generate music with musical constraints.
        
        Args:
            seed_sequence: Initial sequence
            length: Length to generate
            temperature: Randomness control
            key: Musical key constraint
            tempo_constraint: Whether to maintain rhythmic patterns
            
        Returns:
            Generated sequence with constraints applied
        """
        # Basic generation
        generated = self.generate_sequence(seed_sequence, length, temperature)
        
        # Apply key constraint (simple approach)
        if key != 'C':
            generated = self._transpose_to_key(generated, key)
        
        # Apply tempo constraint
        if tempo_constraint:
            generated = self._apply_tempo_constraint(generated, seed_sequence)
        
        return generated
    
    def _transpose_to_key(self, sequence: List[str], target_key: str) -> List[str]:
        """
        Transpose sequence to target key (simplified).
        
        Args:
            sequence: Original sequence
            target_key: Target musical key
            
        Returns:
            Transposed sequence
        """
        # Simplified key transposition mapping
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
    
    def _apply_tempo_constraint(self, sequence: List[str], 
                              reference_sequence: List[str]) -> List[str]:
        """
        Apply tempo/rhythm constraint based on reference sequence.
        
        Args:
            sequence: Generated sequence
            reference_sequence: Reference for tempo pattern
            
        Returns:
            Sequence with applied tempo constraint
        """
        # Simplified: maintain rest pattern from reference
        if len(reference_sequence) < len(sequence):
            return sequence
        
        constrained = []
        for i, note in enumerate(sequence):
            ref_idx = i % len(reference_sequence)
            if reference_sequence[ref_idx] == 'REST':
                # Force rest if reference has rest at this position
                constrained.append('REST')
            else:
                constrained.append(note)
        
        return constrained
    
    def generate_variations(self, seed_sequence: List[str], num_variations: int = 5,
                          length: int = 100, temperature_range: Tuple[float, float] = (0.8, 1.2)) -> List[List[str]]:
        """
        Generate multiple variations of a sequence.
        
        Args:
            seed_sequence: Initial sequence
            num_variations: Number of variations to generate
            length: Length of each variation
            temperature_range: Range of temperatures to use
            
        Returns:
            List of generated variations
        """
        variations = []
        min_temp, max_temp = temperature_range
        
        for i in range(num_variations):
            temperature = min_temp + (max_temp - min_temp) * i / (num_variations - 1)
            strategy = random.choice(['sampling', 'top_k', 'nucleus'])
            
            variation = self.generate_sequence(
                seed_sequence, length, temperature, strategy
            )
            variations.append(variation)
        
        return variations
    
    def interpolate_sequences(self, seq1: List[str], seq2: List[str], 
                            steps: int = 5) -> List[List[str]]:
        """
        Create interpolated sequences between two sequences.
        
        Args:
            seq1: First sequence
            seq2: Second sequence
            steps: Number of interpolation steps
            
        Returns:
            List of interpolated sequences
        """
        # Simplified interpolation: gradually replace notes from seq1 with seq2
        interpolated = []
        min_length = min(len(seq1), len(seq2))
        
        for step in range(steps + 1):
            ratio = step / steps
            interpolated_seq = []
            
            for i in range(min_length):
                if random.random() < ratio:
                    interpolated_seq.append(seq2[i])
                else:
                    interpolated_seq.append(seq1[i])
            
            interpolated.append(interpolated_seq)
        
        return interpolated
    
    def generate_with_genre_style(self, seed_sequence: List[str], genre: str,
                                length: int = 100, temperature: float = 1.0) -> List[str]:
        """
        Generate music in a specific genre style.
        
        Args:
            seed_sequence: Initial sequence
            genre: Target genre ('classical', 'jazz', 'pop', etc.)
            length: Length to generate
            temperature: Randomness control
            
        Returns:
            Generated sequence styled for the genre
        """
        # Genre-specific parameters
        genre_params = {
            'classical': {'temperature': 0.8, 'strategy': 'nucleus'},
            'jazz': {'temperature': 1.2, 'strategy': 'top_k'},
            'pop': {'temperature': 1.0, 'strategy': 'sampling'},
            'electronic': {'temperature': 1.1, 'strategy': 'top_k'},
            'ambient': {'temperature': 0.9, 'strategy': 'nucleus'}
        }
        
        params = genre_params.get(genre, {'temperature': temperature, 'strategy': 'sampling'})
        
        generated = self.generate_sequence(
            seed_sequence, 
            length, 
            params['temperature'], 
            params['strategy']
        )
        
        # Apply genre-specific post-processing
        if genre == 'ambient':
            generated = self._apply_ambient_style(generated)
        elif genre == 'jazz':
            generated = self._apply_jazz_style(generated)
        
        return generated
    
    def _apply_ambient_style(self, sequence: List[str]) -> List[str]:
        """Apply ambient music characteristics."""
        # Increase rest frequency for ambient style
        styled = []
        for i, note in enumerate(sequence):
            if random.random() < 0.2:  # 20% chance to add rest
                styled.append('REST')
            styled.append(note)
        
        return styled
    
    def _apply_jazz_style(self, sequence: List[str]) -> List[str]:
        """Apply jazz music characteristics."""
        # Add some syncopation (simplified)
        styled = []
        for i, note in enumerate(sequence):
            styled.append(note)
            if i % 4 == 1 and random.random() < 0.3:  # Syncopation
                styled.append('REST')
        
        return styled
    
    def get_random_seed(self, length: int = None) -> List[str]:
        """
        Generate a random seed sequence.
        
        Args:
            length: Length of seed sequence
            
        Returns:
            Random seed sequence
        """
        if length is None:
            length = self.sequence_length
        
        seed = []
        notes = list(self.note_to_int.keys())
        
        for _ in range(length):
            seed.append(random.choice(notes))
        
        return seed