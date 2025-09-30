#!/usr/bin/env python3
"""
Test script for dual model functionality
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models.dual_music_generator import get_music_generator

def test_dual_models():
    """Test both LSTM and Transformer models"""
    print("🎵 Testing Dual Model Music Generation 🎵")
    print("=" * 50)
    
    # Get the music generator
    generator = get_music_generator()
    
    # Check available models
    available_models = generator.get_available_models()
    print(f"Available models: {available_models}")
    print(f"Current model: {generator.get_current_model()}")
    print()
    
    if not available_models:
        print("❌ No models available. Please train models first.")
        return
    
    # Test each available model
    for model_type in available_models:
        print(f"🧠 Testing {model_type} model...")
        
        try:
            # Switch to model
            generator.switch_model(model_type)
            print(f"✅ Switched to {model_type}")
            
            # Generate a short sequence
            sequence = generator.generate_sequence(
                length=8,
                temperature=1.0,
                seed=['60', '62', '64', '65']  # C-D-E-F
            )
            
            print(f"🎼 Generated sequence: {sequence}")
            print()
            
        except Exception as e:
            print(f"❌ Error with {model_type}: {e}")
            print()
    
    print("✅ Dual model test completed!")

if __name__ == "__main__":
    test_dual_models()