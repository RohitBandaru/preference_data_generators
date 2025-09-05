"""
Seeded synthetic data generator. It seeds initial prompts from existing
seed datasets located under `data/datasets/synthetic` (or any provided paths)
to diversify the generated data without duplicating prompt generation logic.
"""
from typing import List, Dict, Any, Optional
import os
import random
from datetime import datetime

from .generator_synthetic import Generator
from ..config import GenerationConfig
from ..utils import load_json, save_json


class GeneratorSyntheticSeeded(Generator):
    """Seeded synthetic generator that initializes prompts from seed datasets."""

    def __init__(self, client, config: GenerationConfig = None, seed_paths: Optional[List[str]] = None, rewrite_prompts: bool = False):
        super().__init__(client, config)
        # Accept a list of seed paths or default to the standard synthetic data directory
        self.seed_paths: List[str] = seed_paths or ["data/datasets/synthetic"]
        # If True, rewrite prompts using OpenAI for augmentation
        self.rewrite_prompts: bool = rewrite_prompts

    def _load_seed_prompts(self) -> List[str]:
        prompts: List[str] = []
        for seed_path in self.seed_paths:
            if os.path.isdir(seed_path):
                for fname in os.listdir(seed_path):
                    if not fname.endswith('.json'):
                        continue
                    full = os.path.join(seed_path, fname)
                    try:
                        data = load_json(full)
                    except Exception:
                        continue
                    if isinstance(data, list):
                        for item in data:
                            if isinstance(item, str):
                                v = item.strip()
                                if v:
                                    prompts.append(v)
                            elif isinstance(item, dict):
                                v = item.get("prompt") if isinstance(item.get("prompt"), str) else None
                                if v:
                                    prompts.append(v.strip())
                    elif isinstance(data, dict):
                        # Common pattern: {"prompts": [...]}
                        prompts_area = data.get("prompts") or []
                        for p in prompts_area:
                            if isinstance(p, str):
                                v = p.strip()
                                if v:
                                    prompts.append(v)
        return prompts
    
    def _generate_prompt_from_seed(self, seed: str, variant_index: int) -> str:
        """Return a deterministic variation of a seed prompt.
        variant_index == 0 returns the original seed; higher values append a suffix.
        """
        if not seed:
            return seed
        if variant_index == 0:
            return seed
        suffix = f" [seed_variant_{variant_index+1}]"
        return seed if seed.endswith(suffix) else f"{seed}{suffix}"

    def _augment_prompts(self, seeds: List[str], additional_needed: int) -> List[str]:
        """Generate augmented prompts from existing seeds.

        If rewrite_prompts is enabled, try to rewrite via OpenAI; otherwise do not perform deterministic augmentation.
        """
        augmented: List[str] = []
        if additional_needed <= 0 or not seeds:
            return augmented
        if self.rewrite_prompts:
            # Batch rewrite prompts for better performance
            seeds_to_rewrite = [seeds[j % len(seeds)] for j in range(additional_needed)]
            augmented = self._batch_rewrite_prompts(seeds_to_rewrite)
            return augmented
        return augmented


    def _batch_rewrite_prompts(self, seeds: List[str]) -> List[str]:
        """Batch rewrite multiple seed prompts using OpenAI for better performance."""
        if not seeds:
            return []
        
        # Create messages for all rewriting tasks
        system_prompts = [
            "You are a paraphrasing assistant. Rewrite the given prompt to be semantically equivalent but phrased differently. Keep it concise and natural.",
            "You are a copy editor paraphraser. Paraphrase the following prompt with similar meaning but different wording.",
            "You're an AI paraphraser; restate the prompt with the same meaning but different phrasing, concise.",
            "You are a helpful paraphrasing assistant; rephrase the prompt succinctly with natural language."
        ]
        
        all_messages = []
        for seed in seeds:
            system_prompt = random.choice(system_prompts)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Paraphrase: {seed}"}
            ]
            all_messages.append(messages)
        
        # Use batched completion
        return self.client.batch_completions(
            all_messages,
            desc="Rewriting seed prompts",
            model=self.config.model,
            temperature=0.2,
            max_tokens=self.config.max_tokens
        )

    def _initialize_dataset(self, n_examples: int, filepath: str) -> List[Dict[str, Any]]:
        """Initialize dataset with seeded prompts where available, augmenting prompts if needed."""
        dataset: List[Dict[str, Any]] = []
        seeds = self._load_seed_prompts()
        prompts = self._augment_prompts(seeds, n_examples) if seeds else []

        for i in range(n_examples):
            prompt_seed = prompts[i % len(prompts)] if prompts else None
            dataset.append({
                "id": i,
                "prompt": prompt_seed,
                "response_0": None,
                "response_1": None,
                "preference": None,
                "status": "pending",
                "metadata": {
                    "model": self.config.model,
                    "temperature_range": self.config.temperature_range,
                    "preference_temperature": self.config.preference_temperature,
                    "generated_at": datetime.now().isoformat(),
                }
            })

        save_json(dataset, filepath)
        return dataset 


