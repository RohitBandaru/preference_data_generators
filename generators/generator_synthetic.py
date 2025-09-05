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
from client import ConcurrentOpenAIClient
from prompts import (
    CHAT_PROMPT_GENERATION_SYSTEM,
    RESPONSE_GENERATION_SYSTEM,
    PREFERENCE_GENERATION_SYSTEM,
    get_chat_prompt_generation_prompt,
    get_preference_evaluation_prompt
)


class Generator:
    def __init__(self, client: OpenAI, config: GenerationConfig = None):
        # Wrap the client for batched operations
        if isinstance(client, ConcurrentOpenAIClient):
            self.client = client
        else:
            self.client = ConcurrentOpenAIClient(client)
        self.config = config or GenerationConfig()
    
    
    def generate_chat_prompts(self, n_prompts: int) -> List[str]:
        """Generate chat prompts using batch API."""
        # Create batch requests for prompt generation
        total_batches = (n_prompts + self.config.batch_size - 1) // self.config.batch_size
        all_messages = []
        batch_sizes = []
        
        for batch_num in range(total_batches):
            current_batch_size = min(self.config.batch_size, n_prompts - sum(batch_sizes))
            batch_sizes.append(current_batch_size)
            
            messages = [
                {"role": "system", "content": CHAT_PROMPT_GENERATION_SYSTEM},
                {"role": "user", "content": get_chat_prompt_generation_prompt(current_batch_size)}
            ]
            all_messages.append(messages)
        
        # Execute all prompt generations in batch
        all_responses = self.client.batch_completions(
            all_messages,
            desc="Generating prompts",
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )
        
        # Collect all prompts
        prompts = []
        for i, response in enumerate(all_responses):
            batch_prompts = clean_text_lines(response)
            prompts.extend(batch_prompts)
        
        return prompts[:n_prompts]
    
    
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
        
        # Step 2: Generate response pairs (batched)
        response_indices = [i for i, ex in enumerate(dataset) if ex["prompt"] and not ex["response_0"]]
        if response_indices:
            print(f"Generating responses for {len(response_indices)} examples...")
            temp_low, temp_high = self.config.temperature_range
            
            # Collect all prompts that need responses
            prompts_to_process = [dataset[idx]["prompt"] for idx in response_indices]
            
            # Generate all response pairs in batches
            response_pairs = self.client.batch_response_pairs_sync(
                prompts_to_process,
                RESPONSE_GENERATION_SYSTEM,
                temp_low,
                temp_high,
                self.config.max_tokens,
                self.config.model
            )
            
            # Update dataset with generated responses
            for i, idx in enumerate(response_indices):
                if i < len(response_pairs):
                    response_0, response_1 = response_pairs[i]
                    dataset[idx]["response_0"] = response_0
                    dataset[idx]["response_1"] = response_1
                    dataset[idx]["status"] = "responses_done"
            
            save_json(dataset, intermediate_filepath)
        
        # Step 3: Generate preferences (batched)
        pref_indices = [i for i, ex in enumerate(dataset) if ex["response_0"] and ex["response_1"] and ex["preference"] is None]
        if pref_indices:
            print(f"Generating preferences for {len(pref_indices)} examples...")
            
            # Collect all response pairs that need preference evaluation
            response_pairs = [(dataset[idx]["response_0"], dataset[idx]["response_1"]) for idx in pref_indices]
            
            # Generate all preferences in batch
            preferences = self.client.batch_preferences_sync(
                response_pairs,
                PREFERENCE_GENERATION_SYSTEM,
                get_preference_evaluation_prompt,
                self.config.preference_temperature,
                self.config.max_tokens,
                self.config.model
            )
            
            # Update dataset with generated preferences
            for i, idx in enumerate(pref_indices):
                if i < len(preferences):
                    dataset[idx]["preference"] = preferences[i]
                    dataset[idx]["status"] = "complete"
            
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

    def generate_preference(self, response_0: str, response_1: str) -> int:
        """Generate a single preference comparison between two responses."""
        from prompts import get_preference_evaluation_prompt, PREFERENCE_GENERATION_SYSTEM
        
        # Use the batch method for a single comparison
        preferences = self.client.batch_preferences_sync(
            [(response_0, response_1)],
            PREFERENCE_GENERATION_SYSTEM,
            get_preference_evaluation_prompt,
            temperature=self.config.preference_temperature,
            max_tokens=10,
            model=self.config.model
        )
        
        return preferences[0] if preferences else 0