"""
Simple utility functions for data processing and file operations.
"""
import json
import os
from datetime import datetime
from typing import List, Dict, Any, Optional


def clean_text_lines(text: str, min_length: int = 10) -> List[str]:
    """Clean and parse text into individual lines."""
    cleaned_lines = []
    
    for line in text.split('\n'):
        line = line.strip()
        
        # Skip empty lines and numbered lists
        if not line or any(line.startswith(f'{i}.') for i in range(1, 21)):
            continue
        
        # Remove common prefixes
        for prefix in ['- ', '• ', '* ', 'User: ', 'Prompt: ']:
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break
        
        # Remove quotes if entire line is quoted
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        
        if line and len(line) >= min_length:
            cleaned_lines.append(line)
    
    return cleaned_lines


def parse_preference(text: str) -> Optional[int]:
    """Parse preference value from text, returning 0 or 1."""
    try:
        preference = int(text.strip())
        return preference if preference in [0, 1] else None
    except ValueError:
        return None


def save_json(data: List[Dict[str, Any]], filepath: str) -> None:
    """Save data to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: str) -> Optional[List[Dict[str, Any]]]:
    """Load data from JSON file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def generate_filename(prefix: str, n_examples: int, extension: str = "json") -> str:
    """Generate a timestamped filename."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{n_examples}examples_{timestamp}.{extension}"