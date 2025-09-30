"""
Research Evaluation Metrics and Analysis Tools
==============================================

Comprehensive evaluation framework for research-grade music generation models.
Includes statistical analysis, musical theory validation, and comparative metrics.

Author: Research Team  
Date: 2025
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import entropy
import librosa
import music21
from collections import Counter
import pandas as pd
from typing import List, Dict, Tuple, Optional
import json
import os

class AdvancedMusicMetrics:
    """
    Advanced metrics for music generation evaluation based on music theory
    and computational musicology principles
    """
    
    def __init__(self, vocab_size: int = 128):
        self.vocab_size = vocab_size
        
        # Musical scales and modes
        self.scales = {
            'major': [0, 2, 4, 5, 7, 9, 11],
            'minor': [0, 2, 3, 5, 7, 8, 10],
            'dorian': [0, 2, 3, 5, 7, 9, 10],
            'phrygian': [0, 1, 3, 5, 7, 8, 10],
            'lydian': [0, 2, 4, 6, 7, 9, 11],
            'mixolydian': [0, 2, 4, 5, 7, 9, 10],
            'locrian': [0, 1, 3, 5, 6, 8, 10],
            'pentatonic': [0, 2, 4, 7, 9],
            'blues': [0, 3, 5, 6, 7, 10],
            'chromatic': list(range(12))
        }
        
        # Chord progressions (in semitones from root)
        self.common_progressions = {
            'I-V-vi-IV': [0, 7, 9, 5],  # C-G-Am-F
            'vi-IV-I-V': [9, 5, 0, 7],  # Am-F-C-G
            'I-vi-IV-V': [0, 9, 5, 7],  # C-Am-F-G
            'ii-V-I': [2, 7, 0],        # Dm-G-C
            'I-IV-V': [0, 5, 7],        # C-F-G
        }
    
    def analyze_scale_adherence(self, sequences: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze how well generated sequences adhere to common musical scales
        """
        scale_scores = {}
        
        for scale_name, scale_notes in self.scales.items():
            total_score = 0
            total_notes = 0
            
            for seq in sequences:
                scale_notes_set = set(scale_notes)
                seq_notes = [note % 12 for note in seq if note > 0]  # Remove padding
                
                if len(seq_notes) == 0:
                    continue
                
                # Count notes that fit the scale
                scale_adherent_notes = sum(1 for note in seq_notes if note in scale_notes_set)
                score = scale_adherent_notes / len(seq_notes)
                
                total_score += score
                total_notes += 1
            
            scale_scores[scale_name] = total_score / max(total_notes, 1)
        
        return scale_scores
    
    def analyze_interval_patterns(self, sequences: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze interval patterns in generated music
        """
        all_intervals = []
        
        for seq in sequences:
            seq_clean = [note for note in seq if note > 0]
            if len(seq_clean) < 2:
                continue
            
            intervals = np.diff(seq_clean)
            all_intervals.extend(intervals)
        
        if not all_intervals:
            return {}
        
        interval_counts = Counter(all_intervals)
        total_intervals = len(all_intervals)
        
        # Calculate interval distribution metrics
        metrics = {
            'step_ratio': (interval_counts.get(1, 0) + interval_counts.get(-1, 0)) / total_intervals,
            'skip_ratio': (interval_counts.get(2, 0) + interval_counts.get(-2, 0)) / total_intervals,
            'leap_ratio': sum(interval_counts.get(i, 0) for i in range(-12, 13) 
                            if abs(i) > 3) / total_intervals,
            'mean_interval': np.mean(np.abs(all_intervals)),
            'interval_entropy': entropy(list(interval_counts.values())),
            'unison_ratio': interval_counts.get(0, 0) / total_intervals
        }
        
        return metrics
    
    def analyze_rhythm_patterns(self, sequences: List[np.ndarray], 
                              note_durations: Optional[List[np.ndarray]] = None) -> Dict[str, float]:
        """
        Analyze rhythmic patterns and regularity
        """
        if note_durations is None:
            # Assume equal durations if not provided
            note_durations = [np.ones(len(seq)) for seq in sequences]
        
        rhythm_metrics = {}
        
        # Analyze note duration patterns
        all_durations = []
        for durations in note_durations:
            all_durations.extend(durations)
        
        if all_durations:
            duration_counts = Counter(all_durations)
            total_durations = len(all_durations)
            
            rhythm_metrics.update({
                'duration_entropy': entropy(list(duration_counts.values())),
                'mean_duration': np.mean(all_durations),
                'duration_std': np.std(all_durations),
                'most_common_duration_ratio': max(duration_counts.values()) / total_durations
            })
        
        # Analyze beat patterns (assume 4/4 time)
        beat_patterns = []
        for seq, durations in zip(sequences, note_durations):
            if len(seq) != len(durations):
                continue
            
            # Simple beat analysis (every 4 notes = 1 measure)
            for i in range(0, len(seq) - 4, 4):
                measure_notes = seq[i:i+4]
                measure_durations = durations[i:i+4]
                
                # Check for common rhythmic patterns
                if len(set(measure_durations)) == 1:  # All equal durations
                    beat_patterns.append('even')
                elif measure_durations[0] > measure_durations[1]:  # Strong-weak pattern
                    beat_patterns.append('strong_weak')
                else:
                    beat_patterns.append('irregular')
        
        if beat_patterns:
            pattern_counts = Counter(beat_patterns)
            total_patterns = len(beat_patterns)
            
            rhythm_metrics.update({
                'even_rhythm_ratio': pattern_counts.get('even', 0) / total_patterns,
                'strong_weak_ratio': pattern_counts.get('strong_weak', 0) / total_patterns,
                'irregular_ratio': pattern_counts.get('irregular', 0) / total_patterns
            })
        
        return rhythm_metrics
    
    def analyze_harmonic_progressions(self, sequences: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze harmonic progressions in generated music
        """
        progression_scores = {}
        
        for prog_name, prog_intervals in self.common_progressions.items():
            matches = 0
            total_checks = 0
            
            for seq in sequences:
                seq_clean = [note for note in seq if note > 0]
                if len(seq_clean) < len(prog_intervals):
                    continue
                
                # Check for progression patterns
                for i in range(len(seq_clean) - len(prog_intervals) + 1):
                    segment = seq_clean[i:i + len(prog_intervals)]
                    
                    # Normalize to root position
                    normalized = [(note - segment[0]) % 12 for note in segment]
                    
                    # Check if matches progression (allowing inversions)
                    if self._matches_progression(normalized, prog_intervals):
                        matches += 1
                    
                    total_checks += 1
            
            progression_scores[prog_name] = matches / max(total_checks, 1)
        
        return progression_scores
    
    def _matches_progression(self, normalized_seq: List[int], 
                           progression: List[int], tolerance: int = 1) -> bool:
        """Check if a sequence matches a chord progression within tolerance"""
        if len(normalized_seq) != len(progression):
            return False
        
        for actual, expected in zip(normalized_seq, progression):
            if abs(actual - expected) > tolerance:
                return False
        
        return True
    
    def calculate_music_theory_score(self, sequences: List[np.ndarray]) -> Dict[str, float]:
        """
        Calculate comprehensive music theory adherence score
        """
        # Scale adherence
        scale_scores = self.analyze_scale_adherence(sequences)
        best_scale_score = max(scale_scores.values()) if scale_scores else 0
        
        # Interval patterns
        interval_metrics = self.analyze_interval_patterns(sequences)
        
        # Harmonic progressions
        progression_scores = self.analyze_harmonic_progressions(sequences)
        avg_progression_score = np.mean(list(progression_scores.values())) if progression_scores else 0
        
        # Combined music theory score
        theory_score = {
            'scale_adherence': best_scale_score,
            'interval_quality': 1.0 - min(interval_metrics.get('leap_ratio', 1.0), 1.0),
            'harmonic_coherence': avg_progression_score,
            'overall_theory_score': (best_scale_score + 
                                   (1.0 - min(interval_metrics.get('leap_ratio', 1.0), 1.0)) +
                                   avg_progression_score) / 3
        }
        
        return theory_score

class ModelComparison:
    """
    Framework for comparing different music generation models
    """
    
    def __init__(self):
        self.metrics_calculator = AdvancedMusicMetrics()
    
    def compare_models(self, model_outputs: Dict[str, List[np.ndarray]], 
                      reference_data: Optional[List[np.ndarray]] = None) -> Dict[str, Dict]:
        """
        Comprehensive comparison of multiple models
        """
        comparison_results = {}
        
        for model_name, sequences in model_outputs.items():
            print(f"Evaluating {model_name}...")
            
            # Basic metrics
            basic_metrics = self._calculate_basic_metrics(sequences)
            
            # Music theory metrics
            theory_metrics = self.metrics_calculator.calculate_music_theory_score(sequences)
            
            # Diversity metrics
            diversity_metrics = self._calculate_diversity_metrics(sequences)
            
            # If reference data available, calculate similarity
            similarity_metrics = {}
            if reference_data is not None:
                similarity_metrics = self._calculate_similarity_metrics(sequences, reference_data)
            
            comparison_results[model_name] = {
                'basic_metrics': basic_metrics,
                'theory_metrics': theory_metrics,
                'diversity_metrics': diversity_metrics,
                'similarity_metrics': similarity_metrics
            }
        
        return comparison_results
    
    def _calculate_basic_metrics(self, sequences: List[np.ndarray]) -> Dict[str, float]:
        """Calculate basic statistical metrics"""
        all_notes = np.concatenate([seq for seq in sequences if len(seq) > 0])
        
        if len(all_notes) == 0:
            return {}
        
        return {
            'mean_note': np.mean(all_notes),
            'std_note': np.std(all_notes),
            'note_range': np.max(all_notes) - np.min(all_notes),
            'unique_notes': len(np.unique(all_notes)),
            'sequence_length_mean': np.mean([len(seq) for seq in sequences]),
            'sequence_length_std': np.std([len(seq) for seq in sequences])
        }
    
    def _calculate_diversity_metrics(self, sequences: List[np.ndarray]) -> Dict[str, float]:
        """Calculate diversity and creativity metrics"""
        # Note diversity
        all_notes = np.concatenate([seq for seq in sequences if len(seq) > 0])
        unique_notes_ratio = len(np.unique(all_notes)) / len(all_notes) if len(all_notes) > 0 else 0
        
        # Sequence diversity
        unique_sequences = len(set(tuple(seq) for seq in sequences if len(seq) > 0))
        sequence_diversity = unique_sequences / len(sequences) if len(sequences) > 0 else 0
        
        # Entropy-based diversity
        note_counts = Counter(all_notes)
        note_entropy = entropy(list(note_counts.values())) if note_counts else 0
        
        return {
            'unique_notes_ratio': unique_notes_ratio,
            'sequence_diversity': sequence_diversity,
            'note_entropy': note_entropy,
            'vocab_utilization': len(np.unique(all_notes)) / 128  # Assuming MIDI range
        }
    
    def _calculate_similarity_metrics(self, generated: List[np.ndarray], 
                                    reference: List[np.ndarray]) -> Dict[str, float]:
        """Calculate similarity to reference data"""
        # Note distribution similarity
        gen_notes = np.concatenate([seq for seq in generated if len(seq) > 0])
        ref_notes = np.concatenate([seq for seq in reference if len(seq) > 0])
        
        if len(gen_notes) == 0 or len(ref_notes) == 0:
            return {}
        
        # KL divergence
        gen_dist = np.histogram(gen_notes, bins=128, range=(0, 127), density=True)[0]
        ref_dist = np.histogram(ref_notes, bins=128, range=(0, 127), density=True)[0]
        
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        gen_dist += epsilon
        ref_dist += epsilon
        
        kl_divergence = stats.entropy(gen_dist, ref_dist)
        
        # Statistical tests
        ks_statistic, ks_p_value = stats.ks_2samp(gen_notes, ref_notes)
        
        return {
            'kl_divergence': kl_divergence,
            'ks_statistic': ks_statistic,
            'ks_p_value': ks_p_value,
            'distributional_similarity': 1.0 / (1.0 + kl_divergence)  # Normalized similarity
        }
    
    def create_comparison_report(self, comparison_results: Dict[str, Dict], 
                               output_path: str = "model_comparison_report.html"):
        """Create comprehensive HTML report of model comparison"""
        html_content = self._generate_html_report(comparison_results)
        
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        print(f"Comparison report saved to: {output_path}")
    
    def _generate_html_report(self, results: Dict[str, Dict]) -> str:
        """Generate HTML report content"""
        html = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Music Generation Model Comparison Report</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                .model-section { margin: 30px 0; padding: 20px; border: 1px solid #ddd; }
                .metric-table { width: 100%; border-collapse: collapse; margin: 20px 0; }
                .metric-table th, .metric-table td { padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }
                .metric-table th { background-color: #f2f2f2; }
                .highlight { background-color: #e8f5e8; }
                .summary { background-color: #f0f8ff; padding: 20px; margin: 20px 0; }
            </style>
        </head>
        <body>
            <h1>Music Generation Model Comparison Report</h1>
            <div class="summary">
                <h2>Executive Summary</h2>
                <p>This report provides a comprehensive comparison of music generation models across multiple dimensions including basic statistical metrics, music theory adherence, diversity measures, and similarity to reference data.</p>
            </div>
        """
        
        # Add individual model sections
        for model_name, metrics in results.items():
            html += f"""
            <div class="model-section">
                <h2>{model_name}</h2>
                <h3>Basic Metrics</h3>
                <table class="metric-table">
                    <tr><th>Metric</th><th>Value</th></tr>
            """
            
            for metric, value in metrics.get('basic_metrics', {}).items():
                html += f"<tr><td>{metric}</td><td>{value:.4f}</td></tr>"
            
            html += """
                </table>
                <h3>Music Theory Metrics</h3>
                <table class="metric-table">
                    <tr><th>Metric</th><th>Value</th></tr>
            """
            
            for metric, value in metrics.get('theory_metrics', {}).items():
                html += f"<tr><td>{metric}</td><td>{value:.4f}</td></tr>"
            
            html += "</table></div>"
        
        html += """
        </body>
        </html>
        """
        
        return html

def evaluate_research_model(model_path: str, test_data: np.ndarray, 
                          output_dir: str = "evaluation_results") -> Dict:
    """
    Comprehensive evaluation of a research model
    """
    print(f"Loading model from {model_path}...")
    model = keras.models.load_model(model_path)
    
    print("Generating test samples...")
    # Generate samples for evaluation
    generated_sequences = []
    for i in range(min(50, len(test_data))):  # Generate 50 samples
        seed = test_data[i][:10]  # Use first 10 notes as seed
        generated = model.generate_music(
            tf.expand_dims(seed, 0),
            length=40,
            temperature=0.8
        )
        generated_sequences.append(generated[0, 10:].numpy())
    
    print("Calculating metrics...")
    # Initialize metrics calculator
    metrics_calc = AdvancedMusicMetrics()
    
    # Calculate all metrics
    evaluation_results = {
        'basic_metrics': ModelComparison()._calculate_basic_metrics(generated_sequences),
        'theory_metrics': metrics_calc.calculate_music_theory_score(generated_sequences),
        'diversity_metrics': ModelComparison()._calculate_diversity_metrics(generated_sequences),
        'interval_analysis': metrics_calc.analyze_interval_patterns(generated_sequences),
        'scale_analysis': metrics_calc.analyze_scale_adherence(generated_sequences),
        'progression_analysis': metrics_calc.analyze_harmonic_progressions(generated_sequences)
    }
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    with open(f"{output_dir}/evaluation_results.json", 'w') as f:
        json.dump(evaluation_results, f, indent=2)
    
    # Create visualizations
    create_evaluation_plots(evaluation_results, output_dir)
    
    print(f"Evaluation completed. Results saved to {output_dir}")
    return evaluation_results

def create_evaluation_plots(results: Dict, output_dir: str):
    """Create visualization plots for evaluation results"""
    plt.style.use('seaborn-v0_8')
    
    # Scale adherence plot
    if 'scale_analysis' in results:
        plt.figure(figsize=(12, 6))
        scales = list(results['scale_analysis'].keys())
        scores = list(results['scale_analysis'].values())
        
        plt.bar(scales, scores)
        plt.title('Scale Adherence Analysis')
        plt.xlabel('Musical Scales')
        plt.ylabel('Adherence Score')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/scale_adherence.png", dpi=300)
        plt.close()
    
    # Theory metrics radar chart
    if 'theory_metrics' in results:
        theory_metrics = results['theory_metrics']
        categories = list(theory_metrics.keys())
        values = list(theory_metrics.values())
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False)
        values += values[:1]  # Complete the circle
        angles = np.concatenate((angles, [angles[0]]))
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        ax.plot(angles, values, 'o-', linewidth=2)
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        plt.title('Music Theory Metrics', y=1.08)
        plt.savefig(f"{output_dir}/theory_metrics_radar.png", dpi=300)
        plt.close()
    
    print(f"Evaluation plots saved to {output_dir}")

if __name__ == "__main__":
    # Example usage
    print("Advanced Music Evaluation Framework")
    print("==================================")
    
    # This would be called from the training script or evaluation pipeline
    pass