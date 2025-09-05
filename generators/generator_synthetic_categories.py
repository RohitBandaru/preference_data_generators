"""
Generator that extends the base synthetic generator by introducing explicit
categories to diversify prompts.
"""
from typing import List, Dict, Any, Optional
from datetime import datetime

from .generator_synthetic import Generator
from ..config import GenerationConfig
from ..prompts import CHAT_PROMPT_GENERATION_SYSTEM
from ..utils import clean_text_lines, save_json


class GeneratorSyntheticCategories(Generator):
    """Synthetic data generator that assigns a category to each example and
    uses category-aware prompts to diversify generation.
    """

    def __init__(self, client, config: GenerationConfig = None, categories: Optional[List[str]] = None):
        super().__init__(client, config)
        self.categories: List[str] = categories or []

    def _initialize_dataset(self, n_examples: int, filepath: str) -> List[Dict[str, Any]]:
        """Initialize dataset with category metadata for each example."""
        dataset: List[Dict[str, Any]] = []
        for i in range(n_examples):
            category = self.categories[i % len(self.categories)] if self.categories else None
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
                    "generated_at": datetime.now().isoformat(),
                    "category": category,
                }
            })

        save_json(dataset, filepath)
        return dataset


    def generate_chat_prompts(self, n_prompts: int) -> List[str]:
        # If no categories provided, fallback to base implementation
        if not self.categories:
            return super().generate_chat_prompts(n_prompts)

        # Distribute prompts across categories as evenly as possible
        per_cat = max(1, n_prompts // len(self.categories))
        extra = max(0, n_prompts - per_cat * len(self.categories))

        # Prepare all messages for batch processing
        all_messages = []
        batch_sizes = []
        
        for idx, category in enumerate(self.categories):
            batch_size = per_cat + (1 if idx < extra else 0)
            batch_sizes.append(batch_size)
            messages = [
                {"role": "system", "content": CHAT_PROMPT_GENERATION_SYSTEM},
                {
                    "role": "user",
                    "content": f"Generate {batch_size} prompts for category '{category}', one per line."
                }
            ]
            all_messages.append(messages)
        
        # Execute all category prompt generations in batch
        all_responses = self.client.batch_completions(
            all_messages,
            desc="Generating category prompts",
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )
        
        # Process responses and collect prompts
        prompts: List[str] = []
        for i, response in enumerate(all_responses):
            response_prompts = clean_text_lines(response)
            batch_size = batch_sizes[i]
            prompts.extend(response_prompts[:batch_size])
            if len(prompts) >= n_prompts:
                break

        return prompts[:n_prompts]


