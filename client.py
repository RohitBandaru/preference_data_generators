"""
Async Concurrent OpenAI client for fast API processing.
Targets 50 prompts in 1-2 minutes with 95%+ success rate.
"""
import asyncio
import aiohttp
import json
import time
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from openai import OpenAI
import tqdm.asyncio


@dataclass
class RequestResult:
    """Result of a single API request."""
    prompt: str
    response: str
    status: str  # "success", "failed", "retry_exhausted"
    tokens_used: Optional[int] = None
    error_message: Optional[str] = None
    attempts: int = 0


class ConcurrentOpenAIClient:
    """Concurrent async OpenAI client for high-speed processing."""
    
    def __init__(
        self, 
        sync_client: OpenAI, 
        max_concurrent: int = 25,
        max_retries: int = 5,
        base_delay: float = 1.0
    ):
        self.api_key = sync_client.api_key
        self.max_concurrent = max_concurrent
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.endpoint = "https://api.openai.com/v1/chat/completions"
        
        # Stats tracking
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self.total_tokens_used = 0
    
    async def _make_request(
        self,
        session: aiohttp.ClientSession,
        semaphore: asyncio.Semaphore,
        messages: List[Dict[str, str]],
        model: str = "gpt-4",
        temperature: float = 0.8,
        max_tokens: int = 500,
        **kwargs
    ) -> RequestResult:
        """Make a single API request with retry logic."""
        
        # Extract prompt for result tracking
        prompt = messages[-1]["content"] if messages else "Unknown prompt"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs
        }
        
        async with semaphore:
            for attempt in range(self.max_retries + 1):
                try:
                    async with session.post(
                        self.endpoint,
                        headers=headers,
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=120)
                    ) as response:
                        
                        if response.status == 200:
                            data = await response.json()
                            content = data["choices"][0]["message"]["content"]
                            tokens = data.get("usage", {}).get("total_tokens", 0)
                            
                            return RequestResult(
                                prompt=prompt,
                                response=content.strip(),
                                status="success",
                                tokens_used=tokens,
                                attempts=attempt + 1
                            )
                        
                        elif response.status == 429:  # Rate limit
                            if attempt < self.max_retries:
                                # Exponential backoff with jitter
                                delay = self.base_delay * (2 ** attempt) + (time.time() % 1)
                                await asyncio.sleep(delay)
                                continue
                            else:
                                error_text = await response.text()
                                return RequestResult(
                                    prompt=prompt,
                                    response="",
                                    status="retry_exhausted",
                                    error_message=f"Rate limit exceeded after {self.max_retries} retries",
                                    attempts=attempt + 1
                                )
                        
                        else:
                            error_text = await response.text()
                            return RequestResult(
                                prompt=prompt,
                                response="",
                                status="failed",
                                error_message=f"HTTP {response.status}: {error_text}",
                                attempts=attempt + 1
                            )
                
                except asyncio.TimeoutError:
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.base_delay * (2 ** attempt))
                        continue
                    return RequestResult(
                        prompt=prompt,
                        response="",
                        status="failed",
                        error_message="Request timeout",
                        attempts=attempt + 1
                    )
                
                except Exception as e:
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.base_delay * (2 ** attempt))
                        continue
                    return RequestResult(
                        prompt=prompt,
                        response="",
                        status="failed",
                        error_message=str(e),
                        attempts=attempt + 1
                    )
        
        # This should never be reached
        return RequestResult(
            prompt=prompt,
            response="",
            status="failed",
            error_message="Unexpected error",
            attempts=self.max_retries + 1
        )
    
    def batch_completions(
        self,
        batch_messages: List[List[Dict[str, str]]],
        desc: str = "Processing requests",
        **kwargs
    ) -> List[str]:
        """Process multiple completions concurrently."""
        if not batch_messages:
            return []
        
        async def _async_batch():
            semaphore = asyncio.Semaphore(self.max_concurrent)
            
            # Create aiohttp session
            connector = aiohttp.TCPConnector(limit=100, limit_per_host=50)
            timeout = aiohttp.ClientTimeout(total=300)
            
            async with aiohttp.ClientSession(
                connector=connector,
                timeout=timeout
            ) as session:
                
                # Create tasks for all requests
                tasks = [
                    self._make_request(session, semaphore, messages, **kwargs)
                    for messages in batch_messages
                ]
                
                # Execute with progress tracking
                start_time = time.time()
                results = await tqdm.asyncio.tqdm.gather(
                    *tasks,
                    desc=desc,
                    total=len(tasks),
                    unit="req"
                )
                
                end_time = time.time()
                
                # Update statistics
                self.total_requests += len(results)
                successful = [r for r in results if r.status == "success"]
                self.successful_requests += len(successful)
                self.failed_requests += len(results) - len(successful)
                self.total_tokens_used += sum(r.tokens_used or 0 for r in successful)
                
                # Print statistics
                success_rate = (len(successful) / len(results)) * 100
                duration = end_time - start_time
                rate = len(results) / duration if duration > 0 else 0
                
                print(f"\n📊 Batch Statistics:")
                print(f"   Total requests: {len(results)}")
                print(f"   Successful: {len(successful)} ({success_rate:.1f}%)")
                print(f"   Failed: {len(results) - len(successful)}")
                print(f"   Duration: {duration:.2f}s")
                print(f"   Rate: {rate:.1f} req/s")
                print(f"   Tokens used: {sum(r.tokens_used or 0 for r in successful):,}")
                
                # Log failures if any
                failed = [r for r in results if r.status != "success"]
                if failed:
                    print(f"\n❌ Failed requests ({len(failed)}):")
                    for i, result in enumerate(failed[:5], 1):  # Show first 5 failures
                        print(f"   {i}. {result.error_message}")
                    if len(failed) > 5:
                        print(f"   ... and {len(failed) - 5} more")
                
                # Return responses (empty string for failures)
                return [r.response for r in results]
        
        # Run the async function in a new event loop
        try:
            loop = asyncio.get_running_loop()
            # If we're in an existing loop, we need to handle it differently
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, _async_batch())
                return future.result()
        except RuntimeError:
            # No running loop, we can create one
            return asyncio.run(_async_batch())
    
    def batch_response_pairs(
        self,
        prompts: List[str],
        system_prompt: str,
        temp_low: float,
        temp_high: float,
        max_tokens: int,
        model: str
    ) -> List[Tuple[str, str]]:
        """Generate response pairs concurrently."""
        # Create all messages for both temperatures
        all_messages = []
        all_kwargs = []
        
        for prompt in prompts:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            # Add message twice with different temperatures
            all_messages.extend([messages, messages])
            all_kwargs.extend([
                {"model": model, "temperature": temp_low, "max_tokens": max_tokens},
                {"model": model, "temperature": temp_high, "max_tokens": max_tokens}
            ])
        
        # Group by kwargs to batch requests with same parameters
        from collections import defaultdict
        groups = defaultdict(list)
        indices = defaultdict(list)
        
        for i, (messages, kwargs) in enumerate(zip(all_messages, all_kwargs)):
            # Create a hashable key from kwargs
            key = tuple(sorted(kwargs.items()))
            groups[key].append(messages)
            indices[key].append(i)
        
        # Process each group concurrently
        all_responses = [None] * len(all_messages)
        for kwargs_tuple, messages_list in groups.items():
            kwargs_dict = dict(kwargs_tuple)
            responses = self.batch_completions(messages_list, **kwargs_dict)
            
            # Put responses back in correct order
            for idx, response in zip(indices[kwargs_tuple], responses):
                all_responses[idx] = response
        
        # Pair up responses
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
        """Generate preferences concurrently."""
        # Create messages for all preference evaluations
        all_messages = []
        for response_a, response_b in response_pairs:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": preference_prompt_func(response_a, response_b)}
            ]
            all_messages.append(messages)
        
        # Execute concurrently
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
    
    # Sync wrapper methods for compatibility
    def batch_response_pairs_sync(self, *args, **kwargs) -> List[Tuple[str, str]]:
        """Sync wrapper for batch_response_pairs."""
        return self.batch_response_pairs(*args, **kwargs)
    
    def batch_preferences_sync(self, *args, **kwargs) -> List[int]:
        """Sync wrapper for batch_preferences."""
        return self.batch_preferences(*args, **kwargs)
    
    # Proxy for backward compatibility
    @property
    def chat(self):
        """Provide access to a dummy chat object for compatibility."""
        class DummyChat:
            @property
            def completions(self):
                raise NotImplementedError("Use batch methods instead of individual completions")
        return DummyChat()


# Alias for backward compatibility
BatchedOpenAIClient = ConcurrentOpenAIClient