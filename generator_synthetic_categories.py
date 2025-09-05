"""
Generator that extends the base synthetic generator by introducing explicit
categories to diversify prompts.
"""
from typing import List, Dict, Any, Optional
from datetime import datetime

from generator_synthetic import Generator
from config import GenerationConfig
from prompts import CHAT_PROMPT_GENERATION_SYSTEM
from utils import clean_text_lines, save_json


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

    def _generate_prompts_for_category(self, category: str, batch_size: int) -> List[str]:
        prompts: List[str] = []
        messages = [
            {"role": "system", "content": CHAT_PROMPT_GENERATION_SYSTEM},
            {
                "role": "user",
                "content": f"Generate {batch_size} prompts for category '{category}', one per line."
            }
        ]

        # Reuse the existing client to generate prompts for a specific category
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )

        response_text = response.choices[0].message.content.strip()
        prompts = clean_text_lines(response_text)
        return prompts[:batch_size]

    def generate_chat_prompts(self, n_prompts: int) -> List[str]:
        # If no categories provided, fallback to base implementation
        if not self.categories:
            return super().generate_chat_prompts(n_prompts)

        prompts: List[str] = []
        # Distribute prompts across categories as evenly as possible
        per_cat = max(1, n_prompts // len(self.categories))
        extra = max(0, n_prompts - per_cat * len(self.categories))

        for idx, category in enumerate(self.categories):
            batch_size = per_cat + (1 if idx < extra else 0)
            prompts_for_cat = self._generate_prompts_for_category(category, batch_size)
            prompts.extend(prompts_for_cat)
            if len(prompts) >= n_prompts:
                break

        return prompts[:n_prompts]


