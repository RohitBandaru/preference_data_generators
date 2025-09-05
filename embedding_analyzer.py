#!/usr/bin/env python3
"""
Embedding-based diversity analyzer for preference datasets.

Uses OpenAI's text-embedding-3-small to generate embeddings for prompts and responses,
then computes diversity metrics and generates a comprehensive report.
"""
import os
import json
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, asdict
import glob
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist
import warnings
warnings.filterwarnings('ignore')

from utils import load_json, save_json


@dataclass
class EmbeddingStats:
    """Statistics for embeddings of a dataset."""
    dataset_name: str
    file_path: str
    num_examples: int
    
    # Diversity metrics (based on prompts only)
    prompt_diversity: float
    
    # Clustering metrics (prompts only)
    optimal_clusters: int
    silhouette_score: float
    
    # Similarity metrics
    avg_prompt_similarity: float
    prompt_response_similarity: float
    
    # Additional metrics for context
    response0_diversity: Optional[float] = None
    response1_diversity: Optional[float] = None
    avg_response_similarity: Optional[float] = None
    
    # Embedding metadata
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536


class EmbeddingAnalyzer:
    """Analyzes dataset diversity using OpenAI embeddings."""
    
    def __init__(self, client: OpenAI, model: str = "text-embedding-3-small"):
        self.client = client
        self.model = model
        self.embedding_cache = {}
        
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding for text with caching."""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
            
        response = self.client.embeddings.create(
            model=self.model,
            input=text
        )
        embedding = response.data[0].embedding
        self.embedding_cache[text] = embedding
        return embedding
    
    def get_embeddings_batch(self, texts: List[str], desc: str = "Getting embeddings") -> np.ndarray:
        """Get embeddings for multiple texts efficiently."""
        all_embeddings = []
        
        # Process in batches of 100 (API limit)
        batch_size = 100
        for i in tqdm(range(0, len(texts), batch_size), desc=desc):
            batch = texts[i:i + batch_size]
            
            # Separate cached and uncached texts
            batch_embeddings = [None] * len(batch)
            uncached_texts = []
            uncached_positions = []
            
            for j, text in enumerate(batch):
                if text in self.embedding_cache:
                    batch_embeddings[j] = self.embedding_cache[text]
                else:
                    uncached_texts.append(text)
                    uncached_positions.append(j)
            
            # Get embeddings for uncached texts
            if uncached_texts:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=uncached_texts
                )
                
                # Cache and assign embeddings
                for idx, embedding_data in enumerate(response.data):
                    embedding = embedding_data.embedding
                    text = uncached_texts[idx]
                    self.embedding_cache[text] = embedding
                    batch_embeddings[uncached_positions[idx]] = embedding
            
            # Add all embeddings from this batch
            for emb in batch_embeddings:
                if emb is not None:
                    all_embeddings.append(emb)
        
        return np.array(all_embeddings)
    
    def compute_diversity(self, embeddings: np.ndarray) -> float:
        """Compute diversity as average pairwise cosine distance."""
        if len(embeddings) < 2:
            return 0.0
            
        # Compute cosine similarities
        similarities = cosine_similarity(embeddings)
        
        # Get upper triangle (excluding diagonal)
        n = similarities.shape[0]
        upper_triangle = []
        for i in range(n):
            for j in range(i + 1, n):
                upper_triangle.append(similarities[i, j])
        
        # Diversity = 1 - average similarity
        if upper_triangle:
            avg_similarity = np.mean(upper_triangle)
            return 1.0 - avg_similarity
        return 0.0
    
    def find_optimal_clusters(self, embeddings: np.ndarray, max_clusters: int = 10) -> Tuple[int, float]:
        """Find optimal number of clusters using silhouette analysis."""
        if len(embeddings) < 2:
            return 1, 0.0
            
        max_clusters = min(max_clusters, len(embeddings) - 1)
        if max_clusters < 2:
            return 1, 0.0
            
        best_score = -1
        best_k = 2
        
        from sklearn.metrics import silhouette_score
        
        for k in range(2, max_clusters + 1):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(embeddings)
                score = silhouette_score(embeddings, labels)
                
                if score > best_score:
                    best_score = score
                    best_k = k
            except:
                continue
        
        return best_k, best_score
    
    def analyze_dataset(self, dataset_path: str) -> Optional[EmbeddingStats]:
        """Analyze a single dataset and return embedding statistics."""
        try:
            data = load_json(dataset_path)
            if not data:
                return None
            
            dataset_name = os.path.basename(dataset_path).replace('.json', '')
            print(f"\n🔍 Analyzing: {dataset_name}")
            
            # Extract texts
            prompts = []
            responses_0 = []
            responses_1 = []
            
            for item in data:
                if isinstance(item, dict):
                    prompt = item.get('prompt', '')
                    resp0 = item.get('response_0', '') 
                    resp1 = item.get('response_1', '')
                    
                    if prompt and resp0 and resp1:
                        prompts.append(prompt)
                        responses_0.append(resp0)
                        responses_1.append(resp1)
            
            if not prompts:
                print(f"  ⚠️  No valid data found")
                return None
            
            print(f"  📊 Found {len(prompts)} examples")
            
            # Get embeddings (focus on prompts for main analysis)
            print("  🔄 Computing embeddings...")
            prompt_embeddings = self.get_embeddings_batch(prompts, "Prompt embeddings")
            response0_embeddings = self.get_embeddings_batch(responses_0, "Response 0 embeddings")  
            response1_embeddings = self.get_embeddings_batch(responses_1, "Response 1 embeddings")
            
            # Compute diversity metrics (main diversity based on prompts only)
            print("  📈 Computing diversity metrics...")
            prompt_diversity = self.compute_diversity(prompt_embeddings)
            response0_diversity = self.compute_diversity(response0_embeddings)
            response1_diversity = self.compute_diversity(response1_embeddings)
            
            # Clustering analysis (based on prompts only)
            print("  🎯 Analyzing clusters...")
            optimal_clusters, silhouette_score = self.find_optimal_clusters(prompt_embeddings)
            
            # Similarity analysis
            print("  🔗 Computing similarity metrics...")
            
            # Average prompt similarities
            prompt_sims = cosine_similarity(prompt_embeddings)
            
            # Get upper triangle for prompts
            n_prompts = len(prompts)
            prompt_upper = []
            for i in range(n_prompts):
                for j in range(i + 1, n_prompts):
                    prompt_upper.append(prompt_sims[i, j])
            
            avg_prompt_similarity = np.mean(prompt_upper) if prompt_upper else 0.0
            
            # Optional: response similarity for additional context
            try:
                response_sims = cosine_similarity(np.vstack([response0_embeddings, response1_embeddings]))
                n_responses = len(response0_embeddings) + len(response1_embeddings)
                response_upper = []
                for i in range(n_responses):
                    for j in range(i + 1, n_responses):
                        response_upper.append(response_sims[i, j])
                avg_response_similarity = np.mean(response_upper) if response_upper else 0.0
            except:
                avg_response_similarity = None
            
            # Prompt-response similarity (how related prompts are to their responses)
            prompt_response_sims = []
            for i in range(len(prompts)):
                sim0 = cosine_similarity([prompt_embeddings[i]], [response0_embeddings[i]])[0, 0]
                sim1 = cosine_similarity([prompt_embeddings[i]], [response1_embeddings[i]])[0, 0]
                prompt_response_sims.extend([sim0, sim1])
            
            prompt_response_similarity = np.mean(prompt_response_sims)
            
            return EmbeddingStats(
                dataset_name=dataset_name,
                file_path=dataset_path,
                num_examples=len(prompts),
                prompt_diversity=prompt_diversity,
                optimal_clusters=optimal_clusters,
                silhouette_score=silhouette_score,
                avg_prompt_similarity=avg_prompt_similarity,
                prompt_response_similarity=prompt_response_similarity,
                response0_diversity=response0_diversity,
                response1_diversity=response1_diversity,
                avg_response_similarity=avg_response_similarity
            )
            
        except Exception as e:
            print(f"  ❌ Error analyzing {dataset_path}: {e}")
            return None
    
    def save_embeddings(self, stats_list: List[EmbeddingStats], output_dir: str = "data/analysis"):
        """Save embedding analysis results."""
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save detailed JSON report
        json_data = {
            "analysis_timestamp": datetime.now().isoformat(),
            "embedding_model": self.model,
            "datasets": [asdict(stats) for stats in stats_list],
            "summary": self._generate_summary(stats_list)
        }
        
        json_path = os.path.join(output_dir, f"embedding_report_{timestamp}.json")
        save_json(json_data, json_path)
        
        # Save human-readable text report
        txt_path = os.path.join(output_dir, f"embedding_report_{timestamp}.txt")
        with open(txt_path, 'w') as f:
            f.write(self._generate_text_report(stats_list))
        
        print(f"\n💾 Reports saved:")
        print(f"  📄 JSON: {json_path}")
        print(f"  📝 Text: {txt_path}")
    
    def _generate_summary(self, stats_list: List[EmbeddingStats]) -> Dict[str, Any]:
        """Generate summary statistics."""
        if not stats_list:
            return {}
        
        synthetic_stats = [s for s in stats_list if 'synthetic' in s.file_path.lower()]
        real_stats = [s for s in stats_list if 'real' in s.file_path.lower()]
        
        def avg_metric(stats: List[EmbeddingStats], metric: str) -> float:
            values = [getattr(s, metric) for s in stats]
            return np.mean(values) if values else 0.0
        
        return {
            "total_datasets": len(stats_list),
            "synthetic_datasets": len(synthetic_stats),
            "real_datasets": len(real_stats),
            "avg_prompt_diversity": {
                "all": avg_metric(stats_list, 'prompt_diversity'),
                "synthetic": avg_metric(synthetic_stats, 'prompt_diversity'),
                "real": avg_metric(real_stats, 'prompt_diversity')
            },
            "most_diverse_dataset": max(stats_list, key=lambda x: x.prompt_diversity).dataset_name,
            "least_diverse_dataset": min(stats_list, key=lambda x: x.prompt_diversity).dataset_name
        }
    
    def _generate_text_report(self, stats_list: List[EmbeddingStats]) -> str:
        """Generate human-readable text report."""
        lines = [
            "=" * 60,
            "EMBEDDING-BASED DIVERSITY ANALYSIS REPORT", 
            "=" * 60,
            f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Embedding Model: {self.model}",
            f"Total Datasets: {len(stats_list)}",
            ""
        ]
        
        # Sort by prompt diversity (highest first)
        sorted_stats = sorted(stats_list, key=lambda x: x.prompt_diversity, reverse=True)
        
        for stats in sorted_stats:
            dataset_type = "synthetic" if "synthetic" in stats.file_path.lower() else "real"
            
            lines.extend([
                f"Dataset: {stats.dataset_name} ({dataset_type})",
                f"  File: {stats.file_path}",
                f"  Examples: {stats.num_examples}",
                "",
                f"  📊 Diversity Score (prompts only, higher = more diverse):",
                f"    Prompt Diversity: {stats.prompt_diversity:.3f}",
                f"    (Response 0: {stats.response0_diversity:.3f}" + (f", Response 1: {stats.response1_diversity:.3f})" if stats.response1_diversity else ")") if stats.response0_diversity else "",
                "",
                f"  🎯 Clustering Analysis:",
                f"    Optimal clusters: {stats.optimal_clusters}",
                f"    Silhouette score: {stats.silhouette_score:.3f}",
                "",
                f"  🔗 Similarity Metrics (lower = more diverse):",
                f"    Avg prompt similarity: {stats.avg_prompt_similarity:.3f}",
                f"    Prompt-response relevance: {stats.prompt_response_similarity:.3f}",
                (f"    Avg response similarity: {stats.avg_response_similarity:.3f}" if stats.avg_response_similarity is not None else ""),
                ""
            ])
        
        # Add summary table
        summary = self._generate_summary(stats_list)
        lines.extend([
            "=" * 80,
            "SUMMARY TABLE",
            "=" * 80,
            ""
        ])
        
        # Create summary table
        table_lines = [
            f"{'Dataset':<35} {'Type':<10} {'Examples':<8} {'Diversity':<10} {'Clusters':<8} {'Silhouette':<10}",
            "-" * 80
        ]
        
        for stats in sorted_stats:
            dataset_type = "synthetic" if "synthetic" in stats.file_path.lower() else "real"
            table_lines.append(
                f"{stats.dataset_name[:34]:<35} "
                f"{dataset_type:<10} "
                f"{stats.num_examples:<8} "
                f"{stats.prompt_diversity:<10.3f} "
                f"{stats.optimal_clusters:<8} "
                f"{stats.silhouette_score:<10.3f}"
            )
        
        lines.extend(table_lines)
        lines.extend([
            "",
            "=" * 80,
            "STATISTICS",
            "=" * 80,
            f"Most diverse dataset: {summary.get('most_diverse_dataset', 'N/A')}",
            f"Least diverse dataset: {summary.get('least_diverse_dataset', 'N/A')}",
            "",
            f"Average prompt diversity scores:",
            f"  All datasets: {summary['avg_prompt_diversity']['all']:.3f}",
            f"  Synthetic: {summary['avg_prompt_diversity']['synthetic']:.3f}",
            f"  Real: {summary['avg_prompt_diversity']['real']:.3f}",
            ""
        ])
        
        return "\n".join(lines)


def main():
    """Main function to run embedding analysis."""
    # Load environment
    load_dotenv()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY not found in environment")
        return
    
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    analyzer = EmbeddingAnalyzer(client)
    
    print("🚀 Starting Embedding-Based Diversity Analysis")
    print("=" * 60)
    
    # Find all dataset files
    dataset_paths = []
    
    # Real datasets
    real_pattern = "data/datasets/real/*.json"
    dataset_paths.extend(glob.glob(real_pattern))
    
    # Synthetic datasets  
    synthetic_pattern = "data/datasets/synthetic/*.json"
    dataset_paths.extend(glob.glob(synthetic_pattern))
    
    if not dataset_paths:
        print("❌ No dataset files found!")
        return
    
    print(f"📂 Found {len(dataset_paths)} dataset files")
    
    # Analyze all datasets
    all_stats = []
    for path in dataset_paths:
        stats = analyzer.analyze_dataset(path)
        if stats:
            all_stats.append(stats)
    
    if not all_stats:
        print("❌ No datasets could be analyzed!")
        return
    
    # Save results
    analyzer.save_embeddings(all_stats)
    
    print(f"\n✅ Analysis complete! Processed {len(all_stats)} datasets")
    print(f"🎯 Most diverse: {max(all_stats, key=lambda x: x.prompt_diversity).dataset_name}")
    print(f"📉 Least diverse: {min(all_stats, key=lambda x: x.prompt_diversity).dataset_name}")


if __name__ == "__main__":
    main()