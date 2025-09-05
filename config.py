"""
Configuration settings for the synthetic data generator.
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass
class GenerationConfig:
    """Configuration for synthetic data generation."""
    model: str = "gpt-4"
    temperature: float = 0.8
    temperature_range: Tuple[float, float] = (0.7, 1.2)
    preference_temperature: float = 0.3
    max_tokens: int = 1500
    batch_size: int = 10
    output_dir: str = "data"
    
    # Organized subdirectories
    datasets_dir: str = "data/datasets"
    synthetic_dir: str = "data/datasets/synthetic"
    real_dir: str = "data/datasets/real"
    intermediate_dir: str = "data/intermediate"
    analysis_dir: str = "data/analysis"