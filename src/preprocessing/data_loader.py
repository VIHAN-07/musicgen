import numpy as np
import tensorflow as tf
from typing import List, Tuple, Dict, Optional
import pickle
import os
import logging
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MusicDataLoader:
    """
    Handles loading and preparing music data for training neural networks.
    Creates sequences, batches, and handles data augmentation.
    """
    
    def __init__(self, sequence_length: int = 50, vocab_size: int = 129):
        self.sequence_length = sequence_length
        self.vocab_size = vocab_size
        self.note_to_int = {}
        self.int_to_note = {}
        
    def create_sequences(self, sequences: List[List[str]], note_to_int: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create input-output sequence pairs for training.
        
        Args:
            sequences: List of note sequences
            note_to_int: Mapping from notes to integers
            
        Returns:
            Tuple of (input_sequences, target_sequences)
        """
        input_sequences = []
        target_sequences = []
        
        # Convert sequences to integers
        for sequence in sequences:
            # Convert notes to integers, handling unknown notes
            int_sequence = []
            for note in sequence:
                if note in note_to_int:
                    int_sequence.append(note_to_int[note])
                else:
                    # Handle compound notes (chords) by taking the first note
                    if '_' in note:
                        first_note = note.split('_')[0]
                        if first_note in note_to_int:
                            int_sequence.append(note_to_int[first_note])
                        else:
                            int_sequence.append(note_to_int.get('REST', 0))
                    else:
                        int_sequence.append(note_to_int.get('REST', 0))
            
            # Create sequences of fixed length
            for i in range(len(int_sequence) - self.sequence_length):
                input_seq = int_sequence[i:i + self.sequence_length]
                target_seq = int_sequence[i + 1:i + self.sequence_length + 1]
                
                input_sequences.append(input_seq)
                target_sequences.append(target_seq)
        
        logger.info(f"Created {len(input_sequences)} training sequences")
        
        return np.array(input_sequences), np.array(target_sequences)
    
    def create_one_hot_sequences(self, sequences: List[List[str]], note_to_int: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create one-hot encoded sequences for training.
        
        Args:
            sequences: List of note sequences
            note_to_int: Mapping from notes to integers
            
        Returns:
            Tuple of (input_sequences, target_sequences) as one-hot encoded arrays
        """
        input_sequences, target_sequences = self.create_sequences(sequences, note_to_int)
        
        # Convert to one-hot encoding
        input_one_hot = tf.keras.utils.to_categorical(input_sequences, num_classes=self.vocab_size)
        target_one_hot = tf.keras.utils.to_categorical(target_sequences, num_classes=self.vocab_size)
        
        return input_one_hot, target_one_hot
    
    def prepare_data_for_training(self, data_path: str, test_size: float = 0.2, 
                                 validation_size: float = 0.1) -> Dict:
        """
        Prepare data for training by loading, processing, and splitting.
        
        Args:
            data_path: Path to processed data file
            test_size: Fraction of data to use for testing
            validation_size: Fraction of training data to use for validation
            
        Returns:
            Dictionary containing train, validation, and test sets
        """
        # Load processed data
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        
        sequences = data['sequences']
        self.note_to_int = data['note_to_int']
        self.int_to_note = data['int_to_note']
        self.vocab_size = data['vocab_size']
        
        logger.info(f"Loaded {len(sequences)} sequences with vocab size {self.vocab_size}")
        
        # Split unique source sequences before overlapping windows are constructed.
        sequences = list(dict.fromkeys(tuple(seq) for seq in sequences))
        train_pieces, test_pieces = train_test_split(sequences, test_size=test_size, random_state=42)
        train_pieces, val_pieces = train_test_split(train_pieces, test_size=validation_size, random_state=42)
        X_train, y_train = self.create_sequences(train_pieces, self.note_to_int)
        X_val, y_val = self.create_sequences(val_pieces, self.note_to_int)
        X_test, y_test = self.create_sequences(test_pieces, self.note_to_int)
        if min(len(X_train), len(X_val), len(X_test)) == 0:
            raise ValueError("insufficient independent pieces for nonempty training, validation and test windows")

        logger.info(f"Data splits - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test,
            'note_to_int': self.note_to_int,
            'int_to_note': self.int_to_note,
            'vocab_size': self.vocab_size
        }
    
    def create_data_generator(self, X: np.ndarray, y: np.ndarray, batch_size: int = 64, 
                            shuffle: bool = True) -> tf.data.Dataset:
        """
        Create a TensorFlow data generator for training.
        
        Args:
            X: Input sequences
            y: Target sequences
            batch_size: Batch size for training
            shuffle: Whether to shuffle the data
            
        Returns:
            TensorFlow Dataset object
        """
        dataset = tf.data.Dataset.from_tensor_slices((X, y))
        
        if shuffle:
            dataset = dataset.shuffle(buffer_size=10000)
        
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def augment_sequences(self, sequences: List[List[str]], 
                         transposition_range: int = 12) -> List[List[str]]:
        """
        Augment sequences by transposing them to different keys.
        
        Args:
            sequences: Original sequences
            transposition_range: Range of semitones to transpose (+/-)
            
        Returns:
            Augmented sequences including originals
        """
        augmented = sequences.copy()
        
        for sequence in sequences:
            for transpose in range(-transposition_range, transposition_range + 1, 2):
                if transpose == 0:
                    continue
                
                transposed_sequence = []
                for note_event in sequence:
                    if note_event == 'REST':
                        transposed_sequence.append('REST')
                    else:
                        # Handle single notes and chords
                        if '_' in note_event:
                            # Chord - transpose each note
                            notes = note_event.split('_')
                            transposed_notes = []
                            for note in notes:
                                try:
                                    note_num = int(note)
                                    new_note = note_num + transpose
                                    if 21 <= new_note <= 108:  # Valid MIDI range
                                        transposed_notes.append(str(new_note))
                                except ValueError:
                                    transposed_notes.append(note)
                            
                            if transposed_notes:
                                transposed_sequence.append('_'.join(transposed_notes))
                            else:
                                transposed_sequence.append('REST')
                        else:
                            # Single note
                            try:
                                note_num = int(note_event)
                                new_note = note_num + transpose
                                if 21 <= new_note <= 108:
                                    transposed_sequence.append(str(new_note))
                                else:
                                    transposed_sequence.append('REST')
                            except ValueError:
                                transposed_sequence.append(note_event)
                
                augmented.append(transposed_sequence)
        
        logger.info(f"Augmented data from {len(sequences)} to {len(augmented)} sequences")
        return augmented
    
    def filter_sequences_by_length(self, sequences: List[List[str]], 
                                 min_length: int = None, 
                                 max_length: int = None) -> List[List[str]]:
        """
        Filter sequences by length criteria.
        
        Args:
            sequences: Input sequences
            min_length: Minimum sequence length
            max_length: Maximum sequence length
            
        Returns:
            Filtered sequences
        """
        if min_length is None:
            min_length = self.sequence_length + 1
        
        filtered = []
        for sequence in sequences:
            length = len(sequence)
            if length >= min_length:
                if max_length is None or length <= max_length:
                    filtered.append(sequence)
        
        logger.info(f"Filtered sequences from {len(sequences)} to {len(filtered)}")
        return filtered
    
    def get_sequence_statistics(self, sequences: List[List[str]]) -> Dict:
        """
        Get statistics about the sequences.
        
        Args:
            sequences: List of sequences
            
        Returns:
            Dictionary with statistics
        """
        if not sequences:
            return {}
        
        lengths = [len(seq) for seq in sequences]
        all_notes = []
        for seq in sequences:
            all_notes.extend(seq)
        
        unique_notes = set(all_notes)
        note_counts = {}
        for note in all_notes:
            note_counts[note] = note_counts.get(note, 0) + 1
        
        stats = {
            'total_sequences': len(sequences),
            'total_notes': len(all_notes),
            'unique_notes': len(unique_notes),
            'avg_sequence_length': np.mean(lengths),
            'min_sequence_length': np.min(lengths),
            'max_sequence_length': np.max(lengths),
            'std_sequence_length': np.std(lengths),
            'most_common_notes': sorted(note_counts.items(), 
                                      key=lambda x: x[1], reverse=True)[:10]
        }
        
        return stats