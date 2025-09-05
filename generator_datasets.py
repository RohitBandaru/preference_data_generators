"""
Dataset generator that reads from existing datasets and formats them consistently.
Implements the same interface as the synthetic generator for easy comparison.
"""
import random
import json
from datasets import load_dataset
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime
import os
from tqdm import tqdm

from config import GenerationConfig
from utils import save_json, generate_filename, load_json


class DatasetConfig:
    """Configuration for dataset loading."""
    def __init__(self, name: str, prompt_field: str, chosen_field: str = None, rejected_field: str = None, split: str = "train", subset: str = None):
        self.name = name
        self.prompt_field = prompt_field
        self.chosen_field = chosen_field
        self.rejected_field = rejected_field
        self.split = split
        self.subset = subset


# Available dataset configurations
DATASET_CONFIGS = {
    "hh-rlhf": DatasetConfig(
        name="Anthropic/hh-rlhf",
        prompt_field="chosen",  # Will extract Human: part from chosen conversation
        chosen_field="chosen",
        rejected_field="rejected"
    ),
    "shp": DatasetConfig(
        name="stanfordnlp/SHP",
        prompt_field="history",
        chosen_field="human_ref_A",
        rejected_field="human_ref_B"
    ),
    "rm-static": DatasetConfig(
        name="Dahoas/rm-static", 
        prompt_field="prompt",
        chosen_field="chosen",
        rejected_field="rejected"
    ),
    "helpsteer": DatasetConfig(
        name="nvidia/HelpSteer",
        prompt_field="prompt",
        chosen_field="response",
        rejected_field=None  # Single response dataset
    )
}


class Generator:
    """Generator that reads from existing datasets."""
    
    def __init__(self, dataset_name: str = "hh-rlhf", config: GenerationConfig = None):
        self.dataset_name = dataset_name
        self.config = config or GenerationConfig()
        
        if dataset_name not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(DATASET_CONFIGS.keys())}")
        
        self.dataset_config = DATASET_CONFIGS[dataset_name]
        self._dataset = None
    
    def _load_dataset(self):
        """Load the HuggingFace dataset."""
        if self._dataset is not None:
            return self._dataset
        
        print(f"Loading dataset: {self.dataset_config.name}")
        
        try:
            if self.dataset_config.subset:
                self._dataset = load_dataset(
                    self.dataset_config.name, 
                    self.dataset_config.subset, 
                    split=self.dataset_config.split
                )
            else:
                self._dataset = load_dataset(
                    self.dataset_config.name, 
                    split=self.dataset_config.split
                )
            
            print(f"Loaded {len(self._dataset)} examples from {self.dataset_config.name}")
            return self._dataset
            
        except Exception as e:
            print(f"Failed to load dataset: {e}")
            raise e
    
    def _extract_field(self, example: Dict, field_name: str) -> str:
        """Extract field from example, handling nested fields and lists."""
        if field_name is None:
            return None

        value = example.get(field_name)

        # Handle nested fields
        if '.' in field_name:
            parts = field_name.split('.')
            value = example
            for part in parts:
                value = value.get(part, {})

        # Fallbacks in case the configured field doesn't exist in the real dataset
        if not value:
            if 'prompt' in example:
                value = example.get('prompt')
            elif 'history' in example:
                value = example.get('history')

        if not value:
            if 'response_0' in example and (field_name in ('chosen', 'response_0')):
                value = example.get('response_0')
            if 'response_1' in example and (field_name in ('rejected', 'response_1')):
                value = example.get('response_1')

        # Handle list fields
        if isinstance(value, list) and len(value) > 0:
            if isinstance(value[0], dict):
                return value[-1].get('content', str(value[-1])).strip()
            else:
                return ' '.join(value).strip() if all(isinstance(v, str) for v in value) else str(value[-1]).strip()
        
        return str(value).strip() if value is not None else ""
    
    def _clean_prompt(self, text: str) -> str:
        """Clean prompt text to extract just the user query."""
        if not text:
            return ""
        
        # For HH-RLHF format, extract the human part
        if "Human:" in text:
            # Split by Human/Assistant and take the last human message
            parts = text.split("Human:")
            if len(parts) > 1:
                human_part = parts[-1].split("Assistant:")[0].strip()
                return human_part
        
        return text.strip()
    
    def _extract_response(self, text: str) -> str:
        """Extract assistant response from conversation."""
        if not text:
            return ""
        
        # For HH-RLHF format, extract the assistant part
        if "Assistant:" in text:
            # Find the last Assistant response
            parts = text.split("Assistant:")
            if len(parts) > 1:
                assistant_part = parts[-1].strip()
                # Remove any trailing Human: parts
                if "Human:" in assistant_part:
                    assistant_part = assistant_part.split("Human:")[0].strip()
                return assistant_part
        
        return text.strip()
    
    def generate_dataset(self, n_examples: int, intermediate_filepath: str = None) -> List[Dict[str, Any]]:
        """Generate dataset by sampling from existing datasets."""
        
        # Load the dataset
        dataset = self._load_dataset()
        
        # Sample examples
        if len(dataset) < n_examples:
            print(f"Warning: Dataset has only {len(dataset)} examples, using all")
            n_examples = len(dataset)
        
        # Random sampling
        indices = random.sample(range(len(dataset)), n_examples)
        
        examples = []
        for i, idx in enumerate(tqdm(indices, desc="Processing examples")):
            example = dataset[idx]
            
            # Extract fields
            raw_prompt = self._extract_field(example, self.dataset_config.prompt_field)
            prompt = self._clean_prompt(raw_prompt)
            
            # For HH-RLHF, extract responses from conversation format
            chosen_text = self._extract_field(example, self.dataset_config.chosen_field)
            rejected_text = self._extract_field(example, self.dataset_config.rejected_field) if self.dataset_config.rejected_field else None
            
            response_0 = self._extract_response(chosen_text)
            response_1 = self._extract_response(rejected_text) if rejected_text else None
            
            # Handle single-response datasets
            if response_1 is None:
                response_1 = f"I don't have enough information to provide a helpful response to: {prompt}"
            
            # Create standardized example
            processed_example = {
                "id": i,
                "prompt": prompt,
                "response_0": response_0,
                "response_1": response_1,
                "preference": 0,  # Always prefer response_0 over response_1
                "metadata": {
                    "source": "real_data",
                    "source_dataset": self.dataset_name,
                    "dataset_name": self.dataset_config.name,
                    "original_index": idx,
                    "generated_at": datetime.now().isoformat()
                }
            }
            
            examples.append(processed_example)
        
        print(f"\\nProcessed {len(examples)} examples from {self.dataset_name}")
        return examples
    
    def generate_and_save_dataset(self, n_examples: int, filename: str = None) -> str:
        """Generate dataset and save final result."""
        dataset = self.generate_dataset(n_examples)
        
        # Save dataset
        os.makedirs(self.config.output_dir, exist_ok=True)
        if filename is None:
            filename = generate_filename(f"real_data_{self.dataset_name}", len(dataset))
        
        if not filename.endswith('.json'):
            filename += '.json'
        
        filepath = os.path.join(self.config.output_dir, filename)
        save_json(dataset, filepath)
        
        print(f"Real dataset saved to: {filepath}")
        return filepath

    def save_dataset_to_json(self, dataset: List[Dict[str, Any]], filename: str) -> str:
        """Backward-compatible wrapper to save a dataset to a JSON file."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        if not filename.endswith('.json'):
            filename += '.json'
        filepath = os.path.join(self.config.output_dir, filename)
        save_json(dataset, filepath)
        return filepath


def list_available_datasets() -> List[str]:
    """List all available dataset configurations."""
    return list(DATASET_CONFIGS.keys())


# Example usage
if __name__ == "__main__":
    # Test with hh-rlhf dataset
    generator = Generator(dataset_name="hh-rlhf")
    
    # Generate 3 examples to test
    examples = generator.generate_dataset(30)
    
    print(f"Generated {len(examples)} examples:")
    for i, example in enumerate(examples):
        print(f"\nExample {i+1}:")
        print(f"Prompt: {example['prompt'][:100]}...")
        print(f"Response 0: {example['response_0'][:100]}...")
        print(f"Response 1: {example['response_1'][:100]}...")
        print(f"Preference: {example['preference']}")
    
    print(f"\nAvailable datasets: {list_available_datasets()}")