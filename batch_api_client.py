"""
OpenAI client wrapper with Batch API for improved performance.
"""
import json
import tempfile
import time
from typing import List, Dict, Any, Tuple, Optional
from openai import OpenAI
from tqdm import tqdm
import os


class BatchedOpenAIClient:
    """Wrapper for OpenAI client that uses the Batch API for improved performance."""
    
    def __init__(self, sync_client: OpenAI, poll_interval: float = 10.0):
        self.client = sync_client
        self.poll_interval = poll_interval
    
    def _execute_batch_requests(self, requests: List[Dict[str, Any]], desc: str) -> List[str]:
        """Execute a list of batch requests and return responses."""
        if len(requests) == 0:
            return []
        
        # For small to medium batches, use regular API calls for speed
        if len(requests) <= 50:
            results = []
            for request in tqdm(requests, desc=desc):
                response = self.client.chat.completions.create(**request["body"])
                results.append(response.choices[0].message.content.strip())
            return results
        
        # Create temporary JSONL file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            for request in requests:
                f.write(json.dumps(request) + '\n')
            temp_file_path = f.name
        
        try:
            # Upload file
            with open(temp_file_path, 'rb') as f:
                batch_input_file = self.client.files.create(
                    file=f,
                    purpose="batch"
                )
            
            # Create batch job
            batch_job = self.client.batches.create(
                input_file_id=batch_input_file.id,
                endpoint="/v1/chat/completions",
                completion_window="24h"
            )
            
            # Poll for completion
            print(f"Batch job created: {batch_job.id}")
            pbar = tqdm(desc=desc, total=100, unit="%")
            
            while batch_job.status in ["validating", "in_progress", "finalizing"]:
                time.sleep(self.poll_interval)
                batch_job = self.client.batches.retrieve(batch_job.id)
                
                # Update progress bar based on completion status
                if batch_job.request_counts:
                    completed = batch_job.request_counts.completed or 0
                    total = batch_job.request_counts.total or len(requests)
                    progress = int((completed / total) * 100) if total > 0 else 0
                    pbar.n = progress
                    pbar.refresh()
            
            pbar.close()
            
            if batch_job.status != "completed":
                raise Exception(f"Batch job failed with status: {batch_job.status}")
            
            # Download results
            result_file_id = batch_job.output_file_id
            result_content = self.client.files.content(result_file_id)
            
            # Parse results
            results = [""] * len(requests)
            for line in result_content.text.strip().split('\n'):
                if line.strip():
                    result = json.loads(line)
                    custom_id = result["custom_id"]
                    
                    if "response" in result and "body" in result["response"]:
                        content = result["response"]["body"]["choices"][0]["message"]["content"]
                        # Extract index from custom_id (format: "response-{i}" or "request-{i}")
                        request_idx = int(custom_id.split("-")[1])
                        results[request_idx] = content.strip()
            
            # Cleanup files
            self.client.files.delete(batch_input_file.id)
            self.client.files.delete(result_file_id)
            
            return results
        
        finally:
            # Clean up temp file
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
    
    def batch_completions(
        self, 
        batch_messages: List[List[Dict[str, str]]], 
        desc: str = "Processing batch",
        **kwargs
    ) -> List[str]:
        """Execute multiple completion requests using Batch API."""
        if len(batch_messages) == 0:
            return []
        
        # Create batch requests
        requests = []
        for i, messages in enumerate(batch_messages):
            request = {
                "custom_id": f"request-{i}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "messages": messages,
                    **kwargs
                }
            }
            requests.append(request)
        
        return self._execute_batch_requests(requests, desc)
    
    def batch_response_pairs(
        self,
        prompts: List[str],
        system_prompt: str,
        temp_low: float,
        temp_high: float,
        max_tokens: int,
        model: str
    ) -> List[Tuple[str, str]]:
        """Generate response pairs for multiple prompts using Batch API."""
        # Create batch requests with alternating temperatures
        requests = []
        for i, prompt in enumerate(prompts):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            # Create two requests per prompt (low and high temperature)
            requests.append({
                "custom_id": f"response-{i*2}",
                "method": "POST", 
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "messages": messages,
                    "temperature": temp_low,
                    "max_tokens": max_tokens
                }
            })
            requests.append({
                "custom_id": f"response-{i*2+1}",
                "method": "POST",
                "url": "/v1/chat/completions", 
                "body": {
                    "model": model,
                    "messages": messages,
                    "temperature": temp_high,
                    "max_tokens": max_tokens
                }
            })
        
        # Execute batch
        all_responses = self._execute_batch_requests(requests, "Generating response pairs")
        
        # Pair up responses (every two responses form a pair)
        response_pairs = []
        for i in range(0, len(all_responses), 2):
            response_pairs.append((all_responses[i], all_responses[i + 1]))
        
        return response_pairs
    
    def batch_preferences(
        self,
        response_pairs: List[Tuple[str, str]],
        system_prompt: str,
        preference_prompt_func,
        temperature: float,
        max_tokens: int,
        model: str
    ) -> List[int]:
        """Generate preferences for multiple response pairs using Batch API."""
        # Create messages for all preference evaluations
        all_messages = []
        for response_a, response_b in response_pairs:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": preference_prompt_func(response_a, response_b)}
            ]
            all_messages.append(messages)
        
        # Execute all completions
        responses = self.batch_completions(
            all_messages, 
            desc="Generating preferences",
            model=model, 
            temperature=temperature, 
            max_tokens=max_tokens
        )
        
        # Parse preferences
        from utils import parse_preference
        preferences = []
        for response in responses:
            preference = parse_preference(response)
            preferences.append(preference if preference is not None else 0)
        
        return preferences
    
    def batch_response_pairs_sync(
        self,
        prompts: List[str],
        system_prompt: str,
        temp_low: float,
        temp_high: float,
        max_tokens: int,
        model: str
    ) -> List[Tuple[str, str]]:
        """Generate response pairs using Batch API."""
        return self.batch_response_pairs(
            prompts, system_prompt, temp_low, temp_high, max_tokens, model
        )
    
    def batch_preferences_sync(
        self,
        response_pairs: List[Tuple[str, str]],
        system_prompt: str,
        preference_prompt_func,
        temperature: float,
        max_tokens: int,
        model: str
    ) -> List[int]:
        """Generate preferences using Batch API."""
        return self.batch_preferences(
            response_pairs, system_prompt, preference_prompt_func, 
            temperature, max_tokens, model
        )
    
    # Proxy methods for backward compatibility
    @property
    def chat(self):
        """Provide access to the synchronous chat completions."""
        return self.client.chat