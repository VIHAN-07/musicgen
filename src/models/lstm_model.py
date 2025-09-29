import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Embedding, TimeDistributed, 
    Bidirectional, Attention, Input, BatchNormalization,
    GRU, Conv1D, GlobalMaxPooling1D, Concatenate
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import numpy as np
import logging
from typing import Tuple, Optional, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MusicLSTM:
    """
    LSTM-based model for music generation.
    Supports different architectures and configurations.
    """
    
    def __init__(self, vocab_size: int, sequence_length: int, 
                 embedding_dim: int = 256, lstm_units: int = 512,
                 dropout_rate: float = 0.3, learning_rate: float = 0.001):
        self.vocab_size = vocab_size
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.model = None
        
    def build_simple_lstm(self) -> Model:
        """
        Build a simple LSTM model for music generation.
        
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim, 
                     input_length=self.sequence_length),
            LSTM(self.lstm_units, return_sequences=True, dropout=self.dropout_rate),
            LSTM(self.lstm_units, dropout=self.dropout_rate),
            Dense(self.lstm_units, activation='relu'),
            Dropout(self.dropout_rate),
            Dense(self.vocab_size, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"Built simple LSTM model with {model.count_params()} parameters")
        return model
    
    def build_bidirectional_lstm(self) -> Model:
        """
        Build a bidirectional LSTM model for better context understanding.
        
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim, 
                     input_length=self.sequence_length),
            Bidirectional(LSTM(self.lstm_units, return_sequences=True, 
                              dropout=self.dropout_rate)),
            Bidirectional(LSTM(self.lstm_units, dropout=self.dropout_rate)),
            Dense(self.lstm_units, activation='relu'),
            BatchNormalization(),
            Dropout(self.dropout_rate),
            Dense(self.vocab_size, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"Built bidirectional LSTM model with {model.count_params()} parameters")
        return model
    
    def build_deep_lstm(self, num_layers: int = 3) -> Model:
        """
        Build a deep LSTM model with multiple layers.
        
        Args:
            num_layers: Number of LSTM layers
            
        Returns:
            Compiled Keras model
        """
        model = Sequential()
        model.add(Embedding(self.vocab_size, self.embedding_dim, 
                           input_length=self.sequence_length))
        
        # Add multiple LSTM layers
        for i in range(num_layers):
            return_sequences = i < num_layers - 1
            model.add(LSTM(self.lstm_units, return_sequences=return_sequences,
                          dropout=self.dropout_rate))
            model.add(BatchNormalization())
        
        model.add(Dense(self.lstm_units, activation='relu'))
        model.add(Dropout(self.dropout_rate))
        model.add(Dense(self.vocab_size, activation='softmax'))
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"Built deep LSTM model with {num_layers} layers and {model.count_params()} parameters")
        return model
    
    def build_lstm_with_attention(self) -> Model:
        """
        Build an LSTM model with attention mechanism.
        
        Returns:
            Compiled Keras model
        """
        # Input layer
        inputs = Input(shape=(self.sequence_length,))
        
        # Embedding layer
        embedded = Embedding(self.vocab_size, self.embedding_dim)(inputs)
        
        # LSTM layers with return_sequences=True for attention
        lstm_out = LSTM(self.lstm_units, return_sequences=True, dropout=self.dropout_rate)(embedded)
        lstm_out = LSTM(self.lstm_units, return_sequences=True, dropout=self.dropout_rate)(lstm_out)
        
        # Attention mechanism (simplified)
        attention = Dense(1, activation='tanh')(lstm_out)
        attention = tf.keras.layers.Flatten()(attention)
        attention = tf.keras.layers.Activation('softmax')(attention)
        attention = tf.keras.layers.RepeatVector(self.lstm_units)(attention)
        attention = tf.keras.layers.Permute([2, 1])(attention)
        
        # Apply attention
        attended = tf.keras.layers.multiply([lstm_out, attention])
        attended = tf.keras.layers.Lambda(lambda x: tf.keras.backend.sum(x, axis=1))(attended)
        
        # Dense layers
        dense = Dense(self.lstm_units, activation='relu')(attended)
        dense = BatchNormalization()(dense)
        dense = Dropout(self.dropout_rate)(dense)
        outputs = Dense(self.vocab_size, activation='softmax')(dense)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"Built LSTM with attention model with {model.count_params()} parameters")
        return model
    
    def build_hybrid_model(self) -> Model:
        """
        Build a hybrid model combining CNN and LSTM for better pattern recognition.
        
        Returns:
            Compiled Keras model
        """
        inputs = Input(shape=(self.sequence_length,))
        
        # Embedding
        embedded = Embedding(self.vocab_size, self.embedding_dim)(inputs)
        
        # CNN branch for local patterns
        conv1 = Conv1D(filters=64, kernel_size=3, activation='relu')(embedded)
        conv1 = Conv1D(filters=64, kernel_size=3, activation='relu')(conv1)
        conv1 = GlobalMaxPooling1D()(conv1)
        
        # LSTM branch for sequential patterns
        lstm1 = LSTM(self.lstm_units, return_sequences=True, dropout=self.dropout_rate)(embedded)
        lstm1 = LSTM(self.lstm_units, dropout=self.dropout_rate)(lstm1)
        
        # Combine CNN and LSTM features
        combined = Concatenate()([conv1, lstm1])
        
        # Dense layers
        dense = Dense(self.lstm_units, activation='relu')(combined)
        dense = BatchNormalization()(dense)
        dense = Dropout(self.dropout_rate)(dense)
        outputs = Dense(self.vocab_size, activation='softmax')(dense)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"Built hybrid CNN-LSTM model with {model.count_params()} parameters")
        return model
    
    def build_model(self, architecture: str = 'simple') -> Model:
        """
        Build the specified model architecture.
        
        Args:
            architecture: Type of model to build
                         ('simple', 'bidirectional', 'deep', 'attention', 'hybrid')
        
        Returns:
            Compiled Keras model
        """
        if architecture == 'simple':
            self.model = self.build_simple_lstm()
        elif architecture == 'bidirectional':
            self.model = self.build_bidirectional_lstm()
        elif architecture == 'deep':
            self.model = self.build_deep_lstm()
        elif architecture == 'attention':
            self.model = self.build_lstm_with_attention()
        elif architecture == 'hybrid':
            self.model = self.build_hybrid_model()
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        return self.model
    
    def get_callbacks(self, model_save_path: str, patience: int = 10) -> list:
        """
        Get training callbacks for model training.
        
        Args:
            model_save_path: Path to save the best model
            patience: Patience for early stopping
            
        Returns:
            List of Keras callbacks
        """
        callbacks = [
            ModelCheckpoint(
                filepath=model_save_path,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                mode='min',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=patience // 2,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray,
                   epochs: int = 100, batch_size: int = 64,
                   model_save_path: str = 'best_model.h5') -> dict:
        """
        Train the model with given data.
        
        Args:
            X_train: Training input sequences
            y_train: Training target sequences
            X_val: Validation input sequences
            y_val: Validation target sequences
            epochs: Number of training epochs
            batch_size: Batch size for training
            model_save_path: Path to save the best model
            
        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        callbacks = self.get_callbacks(model_save_path)
        
        # Reshape targets if needed (for sequence-to-one prediction)
        if len(y_train.shape) > 1 and y_train.shape[1] > 1:
            y_train = y_train[:, -1]  # Take last element of each sequence
            y_val = y_val[:, -1]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history.history
    
    def load_model(self, model_path: str):
        """
        Load a saved model.
        
        Args:
            model_path: Path to the saved model
        """
        self.model = tf.keras.models.load_model(model_path)
        logger.info(f"Loaded model from {model_path}")
    
    def save_model(self, model_path: str):
        """
        Save the current model.
        
        Args:
            model_path: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Build and train a model first.")
        
        self.model.save(model_path)
        logger.info(f"Saved model to {model_path}")

class MusicGRU(MusicLSTM):
    """
    GRU-based model for music generation as an alternative to LSTM.
    """
    
    def build_simple_gru(self) -> Model:
        """
        Build a simple GRU model for music generation.
        
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            Embedding(self.vocab_size, self.embedding_dim, 
                     input_length=self.sequence_length),
            GRU(self.lstm_units, return_sequences=True, dropout=self.dropout_rate),
            GRU(self.lstm_units, dropout=self.dropout_rate),
            Dense(self.lstm_units, activation='relu'),
            Dropout(self.dropout_rate),
            Dense(self.vocab_size, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"Built simple GRU model with {model.count_params()} parameters")
        return model
    
    def build_model(self, architecture: str = 'simple') -> Model:
        """
        Build the specified GRU model architecture.
        
        Args:
            architecture: Type of model to build ('simple' for now)
        
        Returns:
            Compiled Keras model
        """
        if architecture == 'simple':
            self.model = self.build_simple_gru()
        else:
            # Fall back to LSTM architectures
            super().build_model(architecture)
        
        return self.model