"""
Simplified synthetic data generator with incremental saving.
"""
from openai import OpenAI
from typing import List, Tuple, Dict, Any, Optional
from datetime import datetime
import os
from tqdm import tqdm

from config import GenerationConfig
from utils import clean_text_lines, parse_preference, save_json, load_json, generate_filename
from prompts import (
    CHAT_PROMPT_GENERATION_SYSTEM,
    RESPONSE_GENERATION_SYSTEM,
    PREFERENCE_GENERATION_SYSTEM,
    get_chat_prompt_generation_prompt,
    get_preference_evaluation_prompt
)


class Generator:
    def __init__(self, client: OpenAI, config: GenerationConfig = None):
        self.client = client
        self.config = config or GenerationConfig()
    
    
    def generate_chat_prompts(self, n_prompts: int) -> List[str]:
        """Generate chat prompts in batches."""
        prompts = []
        total_batches = (n_prompts + self.config.batch_size - 1) // self.config.batch_size
        
        for batch_num in tqdm(range(total_batches), desc="Generating prompts"):
            current_batch_size = min(self.config.batch_size, n_prompts - len(prompts))
            
            messages = [
                {"role": "system", "content": CHAT_PROMPT_GENERATION_SYSTEM},
                {"role": "user", "content": get_chat_prompt_generation_prompt(current_batch_size)}
            ]
            
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )
            
            response_text = response.choices[0].message.content.strip()
            batch_prompts = clean_text_lines(response_text)
            prompts.extend(batch_prompts)
        
        return prompts[:n_prompts]
    
    def generate_single_response(self, prompt: str, temperature: float) -> str:
        """Generate a single response for a prompt."""
        messages = [
            {"role": "system", "content": RESPONSE_GENERATION_SYSTEM},
            {"role": "user", "content": prompt}
        ]
        
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.config.max_tokens
        )
        
        return response.choices[0].message.content.strip()
    
    def generate_preference(self, response_a: str, response_b: str) -> int:
        """Generate preference between two responses."""
        messages = [
            {"role": "system", "content": PREFERENCE_GENERATION_SYSTEM},
            {"role": "user", "content": get_preference_evaluation_prompt(response_a, response_b)}
        ]
        
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.preference_temperature,
            max_tokens=self.config.max_tokens
        )
        
        response_text = response.choices[0].message.content.strip()
        preference = parse_preference(response_text)
        return preference if preference is not None else 0
    
    def _initialize_dataset(self, n_examples: int, filepath: str) -> List[Dict[str, Any]]:
        """Initialize empty dataset file."""
        dataset = []
        for i in range(n_examples):
            dataset.append({
                "id": i,
                "prompt": None,
                "response_0": None,
                "response_1": None,
                "preference": None,
                "status": "pending",
                "metadata": {
                    "model": self.config.model,
                    "temperature_range": self.config.temperature_range,
                    "preference_temperature": self.config.preference_temperature,
                    "generated_at": datetime.now().isoformat()
                }
            })
        
        save_json(dataset, filepath)
        return dataset
    
    def generate_dataset(self, n_examples: int, intermediate_filepath: str = None) -> List[Dict[str, Any]]:
        """Generate complete synthetic dataset with incremental saving."""
        
        # Set up intermediate file
        if intermediate_filepath is None:
            os.makedirs(self.config.intermediate_dir, exist_ok=True)
            filename = generate_filename("intermediate", n_examples)
            intermediate_filepath = os.path.join(self.config.intermediate_dir, filename)
        
        # Load existing or create new dataset
        if os.path.exists(intermediate_filepath):
            print(f"Loading existing progress: {intermediate_filepath}")
            dataset = load_json(intermediate_filepath)
        else:
            print(f"Initializing new dataset: {intermediate_filepath}")
            dataset = self._initialize_dataset(n_examples, intermediate_filepath)
        
        # Step 1: Generate prompts
        prompt_indices = [i for i, ex in enumerate(dataset) if ex["prompt"] is None]
        if prompt_indices:
            print(f"Generating prompts for {len(prompt_indices)} examples...")
            prompts = self.generate_chat_prompts(len(prompt_indices))
            
            for i, prompt in enumerate(prompts):
                if i < len(prompt_indices):
                    dataset[prompt_indices[i]]["prompt"] = prompt
                    dataset[prompt_indices[i]]["status"] = "prompts_done"
            
            save_json(dataset, intermediate_filepath)
        
        # Step 2: Generate response pairs
        response_indices = [i for i, ex in enumerate(dataset) if ex["prompt"] and not ex["response_0"]]
        if response_indices:
            print(f"Generating responses for {len(response_indices)} examples...")
            temp_low, temp_high = self.config.temperature_range
            
            for idx in tqdm(response_indices, desc="Generating responses"):
                prompt = dataset[idx]["prompt"]
                response_0 = self.generate_single_response(prompt, temp_low)
                response_1 = self.generate_single_response(prompt, temp_high)
                
                dataset[idx]["response_0"] = response_0
                dataset[idx]["response_1"] = response_1
                dataset[idx]["status"] = "responses_done"
                
                # Save every 5 examples
                if (idx + 1) % 5 == 0:
                    save_json(dataset, intermediate_filepath)
            
            save_json(dataset, intermediate_filepath)
        
        # Step 3: Generate preferences
        pref_indices = [i for i, ex in enumerate(dataset) if ex["response_0"] and ex["response_1"] and ex["preference"] is None]
        if pref_indices:
            print(f"Generating preferences for {len(pref_indices)} examples...")
            
            for idx in tqdm(pref_indices, desc="Generating preferences"):
                response_0 = dataset[idx]["response_0"]
                response_1 = dataset[idx]["response_1"]
                preference = self.generate_preference(response_0, response_1)
                
                dataset[idx]["preference"] = preference
                dataset[idx]["status"] = "complete"
                
                # Save every 3 examples
                if (idx + 1) % 3 == 0:
                    save_json(dataset, intermediate_filepath)
            
            save_json(dataset, intermediate_filepath)
        
        # Return clean final dataset
        final_dataset = []
        for ex in dataset:
            if ex["status"] == "complete":
                final_dataset.append({
                    "id": ex["id"],
                    "prompt": ex["prompt"],
                    "response_0": ex["response_0"],
                    "response_1": ex["response_1"],
                    "preference": ex["preference"],
                    "metadata": ex["metadata"]
                })
        
        print(f"\\nCompleted! {len(final_dataset)}/{n_examples} examples finished.")
        print(f"Intermediate file: {intermediate_filepath}")
        return final_dataset
    
    def generate_and_save_dataset(self, n_examples: int, filename: str = None) -> str:
        """Generate complete dataset and save final result."""
        dataset = self.generate_dataset(n_examples)
        
        # Save final clean dataset
        os.makedirs(self.config.synthetic_dir, exist_ok=True)
        if filename is None:
            filename = generate_filename("synthetic_dataset", len(dataset))
        
        if not filename.endswith('.json'):
            filename += '.json'
        
        filepath = os.path.join(self.config.synthetic_dir, filename)
        save_json(dataset, filepath)
        
        print(f"Final dataset saved to: {filepath}")
        return filepath

    def save_dataset_to_json(self, dataset: List[Dict[str, Any]], filename: str) -> str:
        """Backward-compatible wrapper to save a dataset to a JSON file."""
        os.makedirs(self.config.synthetic_dir, exist_ok=True)
        if not filename.endswith('.json'):
            filename += '.json'
        filepath = os.path.join(self.config.synthetic_dir, filename)
        save_json(dataset, filepath)
        return filepath