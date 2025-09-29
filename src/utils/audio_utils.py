import numpy as np
import librosa
import soundfile as sf
import pygame
import os
import tempfile
from typing import Optional, List
import logging
import subprocess
import pretty_midi

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioUtils:
    """
    Utility functions for audio processing and playback.
    """
    
    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate
        self.pygame_initialized = False
    
    def init_pygame(self):
        """Initialize pygame mixer for audio playback."""
        if not self.pygame_initialized:
            try:
                pygame.mixer.init(frequency=self.sample_rate, size=-16, channels=2, buffer=512)
                self.pygame_initialized = True
                logger.info("Pygame mixer initialized")
            except Exception as e:
                logger.error(f"Failed to initialize pygame mixer: {e}")
    
    def midi_to_audio(self, midi_path: str, output_path: str, 
                     soundfont_path: Optional[str] = None) -> bool:
        """
        Convert MIDI file to audio using fluidsynth or similar.
        
        Args:
            midi_path: Path to MIDI file
            output_path: Path for output audio file
            soundfont_path: Path to soundfont file (optional)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Try using pretty_midi for synthesis if no soundfont
            if soundfont_path is None:
                return self._midi_to_audio_pretty_midi(midi_path, output_path)
            else:
                return self._midi_to_audio_fluidsynth(midi_path, output_path, soundfont_path)
                
        except Exception as e:
            logger.error(f"Error converting MIDI to audio: {e}")
            return False
    
    def _midi_to_audio_pretty_midi(self, midi_path: str, output_path: str) -> bool:
        """
        Convert MIDI to audio using pretty_midi's built-in synthesis.
        
        Args:
            midi_path: Path to MIDI file
            output_path: Path for output audio file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Load MIDI file
            midi_data = pretty_midi.PrettyMIDI(midi_path)
            
            # Synthesize audio
            audio = midi_data.fluidsynth(fs=self.sample_rate)
            
            # Save audio file
            sf.write(output_path, audio, self.sample_rate)
            logger.info(f"Audio saved to: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error with pretty_midi synthesis: {e}")
            return False
    
    def _midi_to_audio_fluidsynth(self, midi_path: str, output_path: str, 
                                 soundfont_path: str) -> bool:
        """
        Convert MIDI to audio using fluidsynth command line tool.
        
        Args:
            midi_path: Path to MIDI file
            output_path: Path for output audio file
            soundfont_path: Path to soundfont file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            cmd = [
                'fluidsynth',
                '-ni',
                soundfont_path,
                midi_path,
                '-F', output_path,
                '-r', str(self.sample_rate)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                logger.info(f"Audio synthesized with fluidsynth: {output_path}")
                return True
            else:
                logger.error(f"Fluidsynth error: {result.stderr}")
                return False
                
        except FileNotFoundError:
            logger.warning("Fluidsynth not found, falling back to pretty_midi")
            return self._midi_to_audio_pretty_midi(midi_path, output_path)
        except Exception as e:
            logger.error(f"Error with fluidsynth: {e}")
            return False
    
    def play_audio_file(self, audio_path: str) -> bool:
        """
        Play an audio file using pygame.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            True if playback started successfully, False otherwise
        """
        try:
            self.init_pygame()
            
            # Load and play audio
            pygame.mixer.music.load(audio_path)
            pygame.mixer.music.play()
            
            logger.info(f"Playing audio: {audio_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error playing audio: {e}")
            return False
    
    def stop_audio(self):
        """Stop audio playback."""
        try:
            if self.pygame_initialized:
                pygame.mixer.music.stop()
                logger.info("Audio playback stopped")
        except Exception as e:
            logger.error(f"Error stopping audio: {e}")
    
    def is_playing(self) -> bool:
        """
        Check if audio is currently playing.
        
        Returns:
            True if audio is playing, False otherwise
        """
        try:
            if self.pygame_initialized:
                return pygame.mixer.music.get_busy()
            return False
        except:
            return False
    
    def generate_silence(self, duration: float, output_path: str) -> bool:
        """
        Generate a silent audio file.
        
        Args:
            duration: Duration in seconds
            output_path: Path for output file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            samples = int(duration * self.sample_rate)
            silence = np.zeros(samples)
            sf.write(output_path, silence, self.sample_rate)
            logger.info(f"Generated {duration}s of silence: {output_path}")
            return True
        except Exception as e:
            logger.error(f"Error generating silence: {e}")
            return False
    
    def mix_audio_files(self, file_paths: List[str], output_path: str,
                       volumes: Optional[List[float]] = None) -> bool:
        """
        Mix multiple audio files together.
        
        Args:
            file_paths: List of audio file paths
            output_path: Path for mixed output
            volumes: List of volume multipliers for each file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if not file_paths:
                return False
            
            if volumes is None:
                volumes = [1.0] * len(file_paths)
            
            # Load all audio files
            audio_data = []
            max_length = 0
            
            for i, file_path in enumerate(file_paths):
                audio, sr = librosa.load(file_path, sr=self.sample_rate)
                audio = audio * volumes[i]
                audio_data.append(audio)
                max_length = max(max_length, len(audio))
            
            # Pad all audio to same length
            for i in range(len(audio_data)):
                if len(audio_data[i]) < max_length:
                    padding = max_length - len(audio_data[i])
                    audio_data[i] = np.pad(audio_data[i], (0, padding), 'constant')
            
            # Mix audio
            mixed_audio = np.zeros(max_length)
            for audio in audio_data:
                mixed_audio += audio
            
            # Normalize to prevent clipping
            max_val = np.max(np.abs(mixed_audio))
            if max_val > 1.0:
                mixed_audio = mixed_audio / max_val
            
            # Save mixed audio
            sf.write(output_path, mixed_audio, self.sample_rate)
            logger.info(f"Mixed {len(file_paths)} audio files to: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error mixing audio files: {e}")
            return False
    
    def apply_effects(self, input_path: str, output_path: str,
                     effects: dict) -> bool:
        """
        Apply audio effects to a file.
        
        Args:
            input_path: Input audio file path
            output_path: Output audio file path
            effects: Dictionary of effects to apply
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Load audio
            audio, sr = librosa.load(input_path, sr=self.sample_rate)
            
            # Apply reverb effect
            if effects.get('reverb', False):
                audio = self._apply_reverb(audio)
            
            # Apply echo effect
            if effects.get('echo', False):
                audio = self._apply_echo(audio, delay=0.3, decay=0.3)
            
            # Apply volume adjustment
            if 'volume' in effects:
                audio = audio * effects['volume']
            
            # Apply fade in/out
            if effects.get('fade_in', 0) > 0:
                fade_samples = int(effects['fade_in'] * self.sample_rate)
                fade_samples = min(fade_samples, len(audio))
                audio[:fade_samples] *= np.linspace(0, 1, fade_samples)
            
            if effects.get('fade_out', 0) > 0:
                fade_samples = int(effects['fade_out'] * self.sample_rate)
                fade_samples = min(fade_samples, len(audio))
                audio[-fade_samples:] *= np.linspace(1, 0, fade_samples)
            
            # Save processed audio
            sf.write(output_path, audio, self.sample_rate)
            logger.info(f"Applied effects and saved to: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error applying audio effects: {e}")
            return False
    
    def _apply_reverb(self, audio: np.ndarray, room_size: float = 0.5) -> np.ndarray:
        """
        Apply a simple reverb effect.
        
        Args:
            audio: Input audio array
            room_size: Reverb room size (0.0 to 1.0)
            
        Returns:
            Audio with reverb applied
        """
        # Simple reverb using multiple delays
        delays = [0.03, 0.05, 0.07, 0.09]  # in seconds
        decays = [0.4, 0.3, 0.2, 0.1]
        
        reverb_audio = audio.copy()
        
        for delay, decay in zip(delays, decays):
            delay_samples = int(delay * self.sample_rate)
            if delay_samples < len(audio):
                delayed = np.pad(audio, (delay_samples, 0), 'constant')[:-delay_samples]
                reverb_audio += delayed * decay * room_size
        
        return reverb_audio
    
    def _apply_echo(self, audio: np.ndarray, delay: float = 0.3, 
                   decay: float = 0.3) -> np.ndarray:
        """
        Apply echo effect.
        
        Args:
            audio: Input audio array
            delay: Echo delay in seconds
            decay: Echo decay factor
            
        Returns:
            Audio with echo applied
        """
        delay_samples = int(delay * self.sample_rate)
        if delay_samples >= len(audio):
            return audio
        
        echo_audio = audio.copy()
        delayed = np.pad(audio, (delay_samples, 0), 'constant')[:-delay_samples]
        echo_audio += delayed * decay
        
        return echo_audio
    
    def get_audio_info(self, file_path: str) -> dict:
        """
        Get information about an audio file.
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Dictionary with audio file information
        """
        try:
            audio, sr = librosa.load(file_path, sr=None)
            
            return {
                'duration': len(audio) / sr,
                'sample_rate': sr,
                'channels': 1 if audio.ndim == 1 else audio.shape[0],
                'samples': len(audio),
                'max_amplitude': np.max(np.abs(audio)),
                'rms_amplitude': np.sqrt(np.mean(audio**2))
            }
            
        except Exception as e:
            logger.error(f"Error getting audio info: {e}")
            return {}
    
    def cleanup(self):
        """Clean up pygame resources."""
        try:
            if self.pygame_initialized:
                pygame.mixer.quit()
                self.pygame_initialized = False
                logger.info("Pygame mixer cleaned up")
        except Exception as e:
            logger.error(f"Error cleaning up pygame: {e}")