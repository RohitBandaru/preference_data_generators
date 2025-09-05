"""
Agreement analyzer that takes a preference dataset, runs another round of preference inference,
and measures agreement statistics between the original and new preference labels.
"""

import json
import os
from typing import List, Dict, Any, Tuple
from datetime import datetime
from tqdm import tqdm
import argparse
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import handling for both direct execution and module import
import sys
import os
if __name__ == "__main__" or "analyzers" not in __name__:
    # Direct execution - use absolute imports
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import GenerationConfig
    from utils import load_json, save_json
    from generators.generator_synthetic import Generator as SyntheticGenerator
else:
    # Module import - use relative imports
    from ..config import GenerationConfig
    from ..utils import load_json, save_json
    from ..generators.generator_synthetic import Generator as SyntheticGenerator


class AgreementAnalyzer:
    """Analyzes agreement between original and re-inferred preferences."""
    
    def __init__(self, client: OpenAI, config: GenerationConfig = None):
        self.client = client
        self.config = config or GenerationConfig()
        self.generator = SyntheticGenerator(client, config)
    
    def load_dataset(self, filepath: str) -> List[Dict[str, Any]]:
        """Load a preference dataset from JSON file."""
        return load_json(filepath)
    
    def run_preference_inference(self, dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run preference inference on all examples in the dataset."""
        results = []
        
        for example in tqdm(dataset, desc="Running preference inference"):
            # Extract responses
            response_0 = example.get('response_0', '')
            response_1 = example.get('response_1', '')
            original_preference = example.get('preference')
            
            if not response_0 or not response_1:
                # Skip examples without both responses
                result = example.copy()
                result['new_preference'] = None
                result['skipped'] = True
                results.append(result)
                continue
            
            # Generate new preference
            try:
                new_preference = self.generator.generate_preference(response_0, response_1)
                
                # Create result with both preferences
                result = example.copy()
                result['new_preference'] = new_preference
                result['original_preference'] = original_preference
                result['skipped'] = False
                results.append(result)
                
            except Exception as e:
                print(f"Error generating preference for example {example.get('id', 'unknown')}: {e}")
                result = example.copy()
                result['new_preference'] = None
                result['skipped'] = True
                result['error'] = str(e)
                results.append(result)
        
        return results
    
    def calculate_agreement_stats(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate comprehensive agreement statistics."""
        
        # Filter out skipped examples
        valid_results = [r for r in results if not r.get('skipped', False) 
                        and r.get('original_preference') is not None 
                        and r.get('new_preference') is not None]
        
        if not valid_results:
            return {
                'error': 'No valid examples with both preferences',
                'total_examples': len(results),
                'valid_examples': 0
            }
        
        # Basic counts
        total_examples = len(results)
        valid_examples = len(valid_results)
        skipped_examples = total_examples - valid_examples
        
        # Agreement analysis
        agreements = 0
        disagreements = 0
        preference_distribution = {'original': {}, 'new': {}}
        
        # Detailed breakdown
        agreement_breakdown = {
            'both_prefer_0': 0,  # Both prefer response_0
            'both_prefer_1': 0,  # Both prefer response_1
            'original_0_new_1': 0,  # Original prefers 0, new prefers 1
            'original_1_new_0': 0   # Original prefers 1, new prefers 0
        }
        
        for result in valid_results:
            orig_pref = result['original_preference']
            new_pref = result['new_preference']
            
            # Count preference distributions
            preference_distribution['original'][orig_pref] = preference_distribution['original'].get(orig_pref, 0) + 1
            preference_distribution['new'][new_pref] = preference_distribution['new'].get(new_pref, 0) + 1
            
            # Check agreement
            if orig_pref == new_pref:
                agreements += 1
                if orig_pref == 0:
                    agreement_breakdown['both_prefer_0'] += 1
                else:
                    agreement_breakdown['both_prefer_1'] += 1
            else:
                disagreements += 1
                if orig_pref == 0 and new_pref == 1:
                    agreement_breakdown['original_0_new_1'] += 1
                elif orig_pref == 1 and new_pref == 0:
                    agreement_breakdown['original_1_new_0'] += 1
        
        # Calculate percentages
        agreement_rate = agreements / valid_examples if valid_examples > 0 else 0
        disagreement_rate = disagreements / valid_examples if valid_examples > 0 else 0
        
        return {
            'summary': {
                'total_examples': total_examples,
                'valid_examples': valid_examples,
                'skipped_examples': skipped_examples,
                'agreements': agreements,
                'disagreements': disagreements,
                'agreement_rate': agreement_rate,
                'disagreement_rate': disagreement_rate
            },
            'agreement_breakdown': agreement_breakdown,
            'preference_distribution': preference_distribution,
            'analysis': {
                'consistency_score': agreement_rate,
                'preference_bias_original': preference_distribution['original'].get(0, 0) / valid_examples,
                'preference_bias_new': preference_distribution['new'].get(0, 0) / valid_examples,
                'bias_shift': abs(
                    (preference_distribution['original'].get(0, 0) / valid_examples) - 
                    (preference_distribution['new'].get(0, 0) / valid_examples)
                )
            }
        }
    
    def generate_report(self, stats: Dict[str, Any], dataset_info: Dict[str, Any] = None) -> str:
        """Generate a human-readable report of the agreement analysis."""
        
        if 'error' in stats:
            return f"Error in analysis: {stats['error']}"
        
        summary = stats['summary']
        breakdown = stats['agreement_breakdown']
        analysis = stats['analysis']
        
        report = []
        report.append("=" * 60)
        report.append("PREFERENCE AGREEMENT ANALYSIS REPORT")
        report.append("=" * 60)
        
        if dataset_info:
            report.append(f"Dataset: {dataset_info.get('source', 'Unknown')}")
            report.append(f"Analysis run at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report.append("")
        
        # Summary statistics
        report.append("SUMMARY STATISTICS:")
        report.append(f"  Total examples: {summary['total_examples']}")
        report.append(f"  Valid examples: {summary['valid_examples']}")
        report.append(f"  Skipped examples: {summary['skipped_examples']}")
        report.append(f"  Agreement rate: {summary['agreement_rate']:.1%}")
        report.append(f"  Disagreement rate: {summary['disagreement_rate']:.1%}")
        report.append("")
        
        # Detailed breakdown
        report.append("AGREEMENT BREAKDOWN:")
        report.append(f"  Both prefer response_0: {breakdown['both_prefer_0']} ({breakdown['both_prefer_0']/summary['valid_examples']:.1%})")
        report.append(f"  Both prefer response_1: {breakdown['both_prefer_1']} ({breakdown['both_prefer_1']/summary['valid_examples']:.1%})")
        report.append(f"  Original→0, New→1: {breakdown['original_0_new_1']} ({breakdown['original_0_new_1']/summary['valid_examples']:.1%})")
        report.append(f"  Original→1, New→0: {breakdown['original_1_new_0']} ({breakdown['original_1_new_0']/summary['valid_examples']:.1%})")
        report.append("")
        
        # Analysis insights
        report.append("ANALYSIS INSIGHTS:")
        report.append(f"  Consistency score: {analysis['consistency_score']:.1%}")
        report.append(f"  Original preference bias (toward response_0): {analysis['preference_bias_original']:.1%}")
        report.append(f"  New preference bias (toward response_0): {analysis['preference_bias_new']:.1%}")
        report.append(f"  Bias shift magnitude: {analysis['bias_shift']:.1%}")
        report.append("")
        
        # Interpretation
        if analysis['consistency_score'] >= 0.8:
            consistency_level = "High"
        elif analysis['consistency_score'] >= 0.6:
            consistency_level = "Moderate"
        else:
            consistency_level = "Low"
        
        report.append("INTERPRETATION:")
        report.append(f"  Consistency level: {consistency_level}")
        
        if analysis['bias_shift'] > 0.1:
            report.append(f"  Significant preference bias shift detected")
        else:
            report.append(f"  Preference bias is relatively stable")
        
        report.append("")
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def analyze_dataset(self, dataset_filepath: str, output_dir: str = None) -> Tuple[Dict[str, Any], str]:
        """Run complete analysis on a dataset."""
        
        # Load dataset
        print(f"Loading dataset from: {dataset_filepath}")
        dataset = self.load_dataset(dataset_filepath)
        print(f"Loaded {len(dataset)} examples")
        
        # Run preference inference
        print("Running new preference inference...")
        results = self.run_preference_inference(dataset)
        
        # Calculate statistics
        print("Calculating agreement statistics...")
        stats = self.calculate_agreement_stats(results)
        
        # Generate report
        dataset_info = {
            'source': os.path.basename(dataset_filepath),
            'path': dataset_filepath
        }
        report = self.generate_report(stats, dataset_info)
        
        # Save results
        if output_dir is None:
            output_dir = "data/analysis"
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save detailed results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_filename = f"agreement_analysis_{timestamp}.json"
        results_filepath = os.path.join(output_dir, results_filename)
        
        output_data = {
            'metadata': {
                'source_dataset': dataset_filepath,
                'analysis_timestamp': datetime.now().isoformat(),
                'model': self.config.model,
                'config': {
                    'preference_temperature': self.config.preference_temperature,
                    'max_tokens': self.config.max_tokens
                }
            },
            'statistics': stats,
            'results': results
        }
        
        save_json(output_data, results_filepath)
        
        # Save report
        report_filename = f"agreement_report_{timestamp}.txt"
        report_filepath = os.path.join(output_dir, report_filename)
        with open(report_filepath, 'w') as f:
            f.write(report)
        
        print(f"\nAnalysis complete!")
        print(f"Results saved to: {results_filepath}")
        print(f"Report saved to: {report_filepath}")
        
        return stats, report


def main():
    parser = argparse.ArgumentParser(description='Analyze preference agreement in datasets')
    parser.add_argument('dataset_path', help='Path to the preference dataset JSON file')
    parser.add_argument('--output-dir', default='data/analysis', help='Output directory for results')
    parser.add_argument('--model', default='gpt-4', help='OpenAI model to use for preference inference')
    parser.add_argument('--api-key', help='OpenAI API key (or set OPENAI_API_KEY env var)')
    
    args = parser.parse_args()
    
    # Set up OpenAI client
    api_key = args.api_key or os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: OpenAI API key not provided. Use --api-key or set OPENAI_API_KEY environment variable.")
        return
    
    client = OpenAI(api_key=api_key)
    config = GenerationConfig(model=args.model)
    
    # Run analysis
    analyzer = AgreementAnalyzer(client, config)
    stats, report = analyzer.analyze_dataset(args.dataset_path, args.output_dir)
    
    # Print report
    print("\n" + report)


if __name__ == "__main__":
    main()