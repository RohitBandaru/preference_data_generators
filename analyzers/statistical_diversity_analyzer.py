#!/usr/bin/env python3
"""
Statistical diversity analyzer for preference datasets using linguistic measures.

Implements:
- Distinct n-grams (Distinct-k): Ratio of unique n-grams to total n-grams
- N-gram Entropy (Ent-n): Shannon entropy of n-gram distribution

Focus on prompt diversity using statistical linguistic measures.
"""
import os
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, asdict
import glob
import re
from nltk.tokenize import word_tokenize
from nltk.util import ngrams
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

from utils import load_json, save_json


@dataclass
class StatisticalDiversityStats:
    """Statistical diversity statistics for a dataset."""
    dataset_name: str
    file_path: str
    num_examples: int
    total_tokens: int
    unique_tokens: int
    
    # Distinct n-grams (Distinct-k)
    distinct_1: float  # Unigram diversity
    distinct_2: float  # Bigram diversity
    distinct_3: float  # Trigram diversity
    distinct_4: float  # 4-gram diversity
    
    # N-gram Entropy (Ent-n)
    entropy_1: float   # Unigram entropy
    entropy_2: float   # Bigram entropy
    entropy_3: float   # Trigram entropy
    entropy_4: float   # 4-gram entropy
    
    # Additional metrics
    avg_prompt_length: float
    vocab_richness: float  # Type-Token Ratio (TTR)


class StatisticalDiversityAnalyzer:
    """Analyzes dataset diversity using statistical linguistic measures."""
    
    def __init__(self):
        self.stop_words = set([
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'
        ])
    
    def preprocess_text(self, text: str) -> List[str]:
        """Preprocess text and return tokens."""
        if not text:
            return []
        
        # Convert to lowercase and tokenize
        text = text.lower()
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\?\!\,\;\:]', ' ', text)
        
        # Tokenize
        try:
            tokens = word_tokenize(text)
        except:
            # Fallback if NLTK fails
            tokens = text.split()
        
        # Filter out very short tokens and pure numbers
        tokens = [token for token in tokens if len(token) > 1 or token in '.?!']
        
        return tokens
    
    def get_ngrams(self, tokens: List[str], n: int) -> List[Tuple[str, ...]]:
        """Extract n-grams from tokens."""
        if len(tokens) < n:
            return []
        return list(ngrams(tokens, n))
    
    def compute_distinct_k(self, tokens_list: List[List[str]], k: int) -> float:
        """
        Compute Distinct-k: ratio of unique k-grams to total k-grams.
        Higher values indicate more diversity.
        """
        all_ngrams = []
        
        for tokens in tokens_list:
            ngram_list = self.get_ngrams(tokens, k)
            all_ngrams.extend(ngram_list)
        
        if not all_ngrams:
            return 0.0
        
        unique_ngrams = len(set(all_ngrams))
        total_ngrams = len(all_ngrams)
        
        return unique_ngrams / total_ngrams
    
    def compute_entropy_n(self, tokens_list: List[List[str]], n: int) -> float:
        """
        Compute N-gram Entropy: Shannon entropy of n-gram distribution.
        Higher values indicate more diversity.
        """
        ngram_counts = Counter()
        
        for tokens in tokens_list:
            ngram_list = self.get_ngrams(tokens, n)
            ngram_counts.update(ngram_list)
        
        if not ngram_counts:
            return 0.0
        
        total_ngrams = sum(ngram_counts.values())
        entropy = 0.0
        
        for count in ngram_counts.values():
            probability = count / total_ngrams
            if probability > 0:
                entropy -= probability * math.log2(probability)
        
        return entropy
    
    def analyze_dataset(self, dataset_path: str) -> Optional[StatisticalDiversityStats]:
        """Analyze a single dataset and return statistical diversity statistics."""
        try:
            data = load_json(dataset_path)
            if not data:
                return None
            
            dataset_name = os.path.basename(dataset_path).replace('.json', '')
            print(f"\n🔍 Analyzing: {dataset_name}")
            
            # Extract prompts
            prompts = []
            
            for item in data:
                if isinstance(item, dict):
                    prompt = item.get('prompt', '')
                    if prompt:
                        prompts.append(prompt)
            
            if not prompts:
                print(f"  ⚠️  No valid prompts found")
                return None
            
            print(f"  📊 Found {len(prompts)} prompts")
            
            # Preprocess all prompts
            print("  🔄 Tokenizing prompts...")
            all_tokens_list = []
            all_tokens_flat = []
            
            for prompt in prompts:
                tokens = self.preprocess_text(prompt)
                if tokens:  # Only add non-empty token lists
                    all_tokens_list.append(tokens)
                    all_tokens_flat.extend(tokens)
            
            if not all_tokens_list:
                print(f"  ⚠️  No valid tokens found")
                return None
            
            # Basic statistics
            total_tokens = len(all_tokens_flat)
            unique_tokens = len(set(all_tokens_flat))
            avg_prompt_length = total_tokens / len(all_tokens_list)
            vocab_richness = unique_tokens / total_tokens if total_tokens > 0 else 0.0
            
            # Compute Distinct-k measures
            print("  📈 Computing Distinct-k measures...")
            distinct_1 = self.compute_distinct_k(all_tokens_list, 1)
            distinct_2 = self.compute_distinct_k(all_tokens_list, 2)
            distinct_3 = self.compute_distinct_k(all_tokens_list, 3)
            distinct_4 = self.compute_distinct_k(all_tokens_list, 4)
            
            # Compute N-gram Entropy measures
            print("  🎯 Computing N-gram Entropy measures...")
            entropy_1 = self.compute_entropy_n(all_tokens_list, 1)
            entropy_2 = self.compute_entropy_n(all_tokens_list, 2)
            entropy_3 = self.compute_entropy_n(all_tokens_list, 3)
            entropy_4 = self.compute_entropy_n(all_tokens_list, 4)
            
            return StatisticalDiversityStats(
                dataset_name=dataset_name,
                file_path=dataset_path,
                num_examples=len(prompts),
                total_tokens=total_tokens,
                unique_tokens=unique_tokens,
                distinct_1=distinct_1,
                distinct_2=distinct_2,
                distinct_3=distinct_3,
                distinct_4=distinct_4,
                entropy_1=entropy_1,
                entropy_2=entropy_2,
                entropy_3=entropy_3,
                entropy_4=entropy_4,
                avg_prompt_length=avg_prompt_length,
                vocab_richness=vocab_richness
            )
            
        except Exception as e:
            print(f"  ❌ Error analyzing {dataset_path}: {e}")
            return None
    
    def save_analysis(self, stats_list: List[StatisticalDiversityStats], output_dir: str = "data/analysis"):
        """Save statistical diversity analysis results."""
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save detailed JSON report
        json_data = {
            "analysis_timestamp": datetime.now().isoformat(),
            "analysis_type": "statistical_linguistic_diversity",
            "datasets": [asdict(stats) for stats in stats_list],
            "summary": self._generate_summary(stats_list)
        }
        
        json_path = os.path.join(output_dir, f"statistical_diversity_report_{timestamp}.json")
        save_json(json_data, json_path)
        
        # Save human-readable text report
        txt_path = os.path.join(output_dir, f"statistical_diversity_report_{timestamp}.txt")
        with open(txt_path, 'w') as f:
            f.write(self._generate_text_report(stats_list))
        
        print(f"\n💾 Reports saved:")
        print(f"  📄 JSON: {json_path}")
        print(f"  📝 Text: {txt_path}")
    
    def _generate_summary(self, stats_list: List[StatisticalDiversityStats]) -> Dict[str, Any]:
        """Generate summary statistics."""
        if not stats_list:
            return {}
        
        synthetic_stats = [s for s in stats_list if 'synthetic' in s.file_path.lower()]
        real_stats = [s for s in stats_list if 'real' in s.file_path.lower()]
        
        def avg_metric(stats: List[StatisticalDiversityStats], metric: str) -> float:
            values = [getattr(s, metric) for s in stats]
            return sum(values) / len(values) if values else 0.0
        
        # Find most and least diverse by distinct_2 (bigram diversity)
        most_diverse = max(stats_list, key=lambda x: x.distinct_2)
        least_diverse = min(stats_list, key=lambda x: x.distinct_2)
        
        return {
            "total_datasets": len(stats_list),
            "synthetic_datasets": len(synthetic_stats),
            "real_datasets": len(real_stats),
            "avg_distinct_2": {
                "all": avg_metric(stats_list, 'distinct_2'),
                "synthetic": avg_metric(synthetic_stats, 'distinct_2'),
                "real": avg_metric(real_stats, 'distinct_2')
            },
            "avg_entropy_2": {
                "all": avg_metric(stats_list, 'entropy_2'),
                "synthetic": avg_metric(synthetic_stats, 'entropy_2'),
                "real": avg_metric(real_stats, 'entropy_2')
            },
            "most_diverse_dataset": most_diverse.dataset_name,
            "least_diverse_dataset": least_diverse.dataset_name,
            "highest_distinct_2": most_diverse.distinct_2,
            "lowest_distinct_2": least_diverse.distinct_2
        }
    
    def _generate_text_report(self, stats_list: List[StatisticalDiversityStats]) -> str:
        """Generate human-readable text report."""
        lines = [
            "=" * 100,
            "STATISTICAL LINGUISTIC DIVERSITY ANALYSIS REPORT", 
            "=" * 100,
            f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Total Datasets: {len(stats_list)}",
            "",
            "MEASURES:",
            "- Distinct-k: Ratio of unique k-grams to total k-grams (higher = more diverse)",
            "- Entropy-n: Shannon entropy of n-gram distribution (higher = more diverse)",
            "- Analysis based on PROMPTS only",
            ""
        ]
        
        # Sort by bigram diversity (distinct_2)
        sorted_stats = sorted(stats_list, key=lambda x: x.distinct_2, reverse=True)
        
        # Detailed analysis for each dataset
        for stats in sorted_stats:
            dataset_type = "synthetic" if "synthetic" in stats.file_path.lower() else "real"
            
            lines.extend([
                f"Dataset: {stats.dataset_name} ({dataset_type})",
                f"  File: {stats.file_path}",
                f"  Examples: {stats.num_examples}",
                f"  Total tokens: {stats.total_tokens:,}",
                f"  Unique tokens: {stats.unique_tokens:,}",
                f"  Avg prompt length: {stats.avg_prompt_length:.1f} tokens",
                f"  Vocab richness (TTR): {stats.vocab_richness:.3f}",
                "",
                f"  📊 Distinct-k Measures (higher = more diverse):",
                f"    Distinct-1 (unigrams): {stats.distinct_1:.3f}",
                f"    Distinct-2 (bigrams):  {stats.distinct_2:.3f}",
                f"    Distinct-3 (trigrams): {stats.distinct_3:.3f}",
                f"    Distinct-4 (4-grams):  {stats.distinct_4:.3f}",
                "",
                f"  🎯 Entropy-n Measures (higher = more diverse):",
                f"    Entropy-1 (unigrams): {stats.entropy_1:.2f} bits",
                f"    Entropy-2 (bigrams):  {stats.entropy_2:.2f} bits",
                f"    Entropy-3 (trigrams): {stats.entropy_3:.2f} bits",
                f"    Entropy-4 (4-grams):  {stats.entropy_4:.2f} bits",
                ""
            ])
        
        # Summary table
        summary = self._generate_summary(stats_list)
        lines.extend([
            "=" * 100,
            "SUMMARY TABLE",
            "=" * 100,
            ""
        ])
        
        # Table headers
        table_lines = [
            f"{'Dataset':<35} {'Type':<10} {'Examples':<8} {'Tokens':<8} {'Dist-2':<8} {'Ent-2':<8} {'TTR':<8}",
            "-" * 100
        ]
        
        # Table rows
        for stats in sorted_stats:
            dataset_type = "synthetic" if "synthetic" in stats.file_path.lower() else "real"
            table_lines.append(
                f"{stats.dataset_name[:34]:<35} "
                f"{dataset_type:<10} "
                f"{stats.num_examples:<8} "
                f"{stats.total_tokens:<8} "
                f"{stats.distinct_2:<8.3f} "
                f"{stats.entropy_2:<8.1f} "
                f"{stats.vocab_richness:<8.3f}"
            )
        
        lines.extend(table_lines)
        lines.extend([
            "",
            "=" * 100,
            "STATISTICS",
            "=" * 100,
            f"Most diverse dataset (Distinct-2): {summary.get('most_diverse_dataset', 'N/A')} ({summary.get('highest_distinct_2', 0):.3f})",
            f"Least diverse dataset (Distinct-2): {summary.get('least_diverse_dataset', 'N/A')} ({summary.get('lowest_distinct_2', 0):.3f})",
            "",
            f"Average Distinct-2 (Bigram Diversity):",
            f"  All datasets: {summary['avg_distinct_2']['all']:.3f}",
            f"  Synthetic: {summary['avg_distinct_2']['synthetic']:.3f}",
            f"  Real: {summary['avg_distinct_2']['real']:.3f}",
            "",
            f"Average Entropy-2 (Bigram Entropy):",
            f"  All datasets: {summary['avg_entropy_2']['all']:.1f} bits",
            f"  Synthetic: {summary['avg_entropy_2']['synthetic']:.1f} bits",
            f"  Real: {summary['avg_entropy_2']['real']:.1f} bits",
            ""
        ])
        
        return "\n".join(lines)


def main():
    """Main function to run statistical diversity analysis."""
    print("🚀 Starting Statistical Linguistic Diversity Analysis")
    print("=" * 70)
    
    analyzer = StatisticalDiversityAnalyzer()
    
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
    analyzer.save_analysis(all_stats)
    
    print(f"\n✅ Analysis complete! Processed {len(all_stats)} datasets")
    print(f"🎯 Most diverse (Distinct-2): {max(all_stats, key=lambda x: x.distinct_2).dataset_name}")
    print(f"📉 Least diverse (Distinct-2): {min(all_stats, key=lambda x: x.distinct_2).dataset_name}")


if __name__ == "__main__":
    main()