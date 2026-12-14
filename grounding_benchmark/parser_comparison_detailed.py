import json
import time
from helper_functions import compare_ideal_and_predicted
from collections import defaultdict

class ParserComparisonVisualizer:
    """Detailed comparison and visualization of parser outputs vs ground truth"""
    
    def __init__(self, verbal_inputs_path, ground_truth_path, sar_data_path):
        # Load all data
        with open(verbal_inputs_path, 'r') as f:
            self.verbal_inputs = json.load(f)
        
        with open(ground_truth_path, 'r') as f:
            self.ground_truth = json.load(f)
        
        with open(sar_data_path, 'r') as f:
            data = json.load(f)
            self.location_coords = data["locations_in_the_map_and_the_corresponding_coordinates"]
    
    def test_single_input(self, parser, input_key, verbose=True):
        """Test parser on a single input and show detailed results"""
        
        # Get the verbal input
        verbal_input_data = self.verbal_inputs[input_key]
        text = verbal_input_data['content']
        description = verbal_input_data.get('description', 'N/A')
        
        # Get ground truth
        gt_data = self.ground_truth[input_key]
        ideal = gt_data["locations_in_the_map_and_the_corresponding_coordinates"]
        
        # Parse the input
        start_time = time.time()
        predicted_list = parser.parse(text)
        elapsed_time = time.time() - start_time
        
        # Run comparison
        comparison = compare_ideal_and_predicted(ideal, predicted_list)
        
        # Display results
        if verbose:
            self._display_detailed_results(
                input_key, description, text, 
                ideal, predicted_list, 
                comparison, elapsed_time
            )
        
        return {
            'input_key': input_key,
            'description': description,
            'text': text,
            'ideal': ideal,
            'predicted': predicted_list,
            'comparison': comparison,
            'elapsed_time': elapsed_time
        }
    
    def _display_detailed_results(self, input_key, description, text, 
                                  ideal, predicted, comparison, elapsed_time):
        """Display detailed comparison results"""
        
        print("\n" + "="*80)
        print(f"TEST CASE: {input_key}")
        print("="*80)
        print(f"Description: {description}")
        print(f"\n📝 VERBAL INPUT:")
        print("-" * 80)
        print(text)
        
        print(f"\n\n✅ GROUND TRUTH (Expected {len(ideal)} locations):")
        print("-" * 80)
        for location, data in ideal.items():
            print(f"  • {location:25s} → {data['classification']}")
        
        print(f"\n\n🤖 PARSER OUTPUT (Found {len(predicted)} locations):")
        print("-" * 80)
        if predicted:
            for item in predicted:
                print(f"  • {item['location']:25s} → {item['category']}")
        else:
            print("  (No locations extracted)")
        
        print(f"\n\n📊 COMPARISON RESULTS:")
        print("-" * 80)
        print(f"  Parsing Time:              {elapsed_time:.3f}s")
        print(f"  Total Locations:           {comparison['total_locations']}")
        print(f"  Correct Locations:         {comparison['correct_locations']}")
        print(f"  Correct Classifications:   {comparison['correct_classifications']}")
        print(f"  Hallucinated Locations:    {comparison['hallucinated_locations']}")
        print(f"  Raw Accuracy:              {comparison['raw_accuracy']:.2f}%")
        print(f"  Adjusted Accuracy:         {comparison['adjusted_accuracy']:.2f}%")
        
        # Show errors in detail
        errors = comparison['errors']
        
        if errors['missing_locations']:
            print(f"\n\n❌ MISSING LOCATIONS ({len(errors['missing_locations'])} errors):")
            print("-" * 80)
            for error in errors['missing_locations']:
                print(f"  • {error['location']:25s} (expected: {error['expected']['classification']})")
        
        if errors['hallucinated_locations']:
            print(f"\n\n👻 HALLUCINATED LOCATIONS ({len(errors['hallucinated_locations'])} errors):")
            print("-" * 80)
            for error in errors['hallucinated_locations']:
                print(f"  • {error['location']:25s} (predicted: {error['predicted']['classification']})")
        
        if errors['classification_errors']:
            print(f"\n\n⚠️  CLASSIFICATION ERRORS ({len(errors['classification_errors'])} errors):")
            print("-" * 80)
            for error in errors['classification_errors']:
                print(f"  • {error['location']:25s} predicted={error['predicted']}, expected={error['expected']}")
        
        print("\n")
    
    def test_dataset(self, parser, dataset_keys, parser_name="Parser"):
        """Test parser on multiple inputs and aggregate results"""
        
        print(f"\n{'='*80}")
        print(f"TESTING {parser_name} ON {len(dataset_keys)} INPUTS")
        print(f"{'='*80}\n")
        
        all_results = []
        aggregate_metrics = defaultdict(list)
        
        for key in dataset_keys:
            result = self.test_single_input(parser, key, verbose=True)
            all_results.append(result)
            
            # Collect metrics
            comp = result['comparison']
            aggregate_metrics['raw_accuracy'].append(comp['raw_accuracy'])
            aggregate_metrics['adjusted_accuracy'].append(comp['adjusted_accuracy'])
            aggregate_metrics['hallucinated_locations'].append(comp['hallucinated_locations'])
            aggregate_metrics['elapsed_time'].append(result['elapsed_time'])
            aggregate_metrics['correct_locations'].append(comp['correct_locations'])
            aggregate_metrics['correct_classifications'].append(comp['correct_classifications'])
            aggregate_metrics['total_locations'].append(comp['total_locations'])
        
        # Display aggregate summary
        self._display_aggregate_summary(parser_name, aggregate_metrics, len(dataset_keys))
        
        return all_results, aggregate_metrics
    
    def _display_aggregate_summary(self, parser_name, metrics, num_tests):
        """Display summary statistics across all tests"""
        
        print("\n" + "="*80)
        print(f"AGGREGATE SUMMARY: {parser_name} ({num_tests} test cases)")
        print("="*80)
        
        print(f"\n📈 ACCURACY METRICS:")
        print("-" * 80)
        print(f"  Average Raw Accuracy:      {sum(metrics['raw_accuracy'])/num_tests:.2f}%")
        print(f"  Average Adjusted Accuracy: {sum(metrics['adjusted_accuracy'])/num_tests:.2f}%")
        print(f"  Best Accuracy:             {max(metrics['raw_accuracy']):.2f}%")
        print(f"  Worst Accuracy:            {min(metrics['raw_accuracy']):.2f}%")
        
        print(f"\n⏱️  PERFORMANCE METRICS:")
        print("-" * 80)
        print(f"  Average Time:              {sum(metrics['elapsed_time'])/num_tests:.3f}s")
        print(f"  Total Time:                {sum(metrics['elapsed_time']):.3f}s")
        print(f"  Min Time:                  {min(metrics['elapsed_time']):.3f}s")
        print(f"  Max Time:                  {max(metrics['elapsed_time']):.3f}s")
        
        print(f"\n🎯 EXTRACTION METRICS:")
        print("-" * 80)
        total_expected = sum(metrics['total_locations'])
        total_found = sum(metrics['correct_locations'])
        total_classified = sum(metrics['correct_classifications'])
        print(f"  Total Expected Locations:  {total_expected}")
        print(f"  Total Found Correctly:     {total_found}")
        print(f"  Total Classified Correctly:{total_classified}")
        print(f"  Total Hallucinations:      {sum(metrics['hallucinated_locations'])}")
        print(f"  Location Recall:           {(total_found/total_expected*100):.2f}%")
        print(f"  Classification Precision:  {(total_classified/total_found*100 if total_found > 0 else 0):.2f}%")
        
        # Success rate (100% accuracy)
        perfect_scores = sum(1 for acc in metrics['raw_accuracy'] if acc == 100.0)
        print(f"\n✨ SUCCESS RATE:")
        print("-" * 80)
        print(f"  Perfect Extractions:       {perfect_scores}/{num_tests} ({perfect_scores/num_tests*100:.2f}%)")
        
        print("\n")
    
    def compare_parsers(self, parsers_dict, dataset_keys):
        """Compare multiple parsers side by side"""
        
        print("\n" + "="*80)
        print(f"COMPARING {len(parsers_dict)} PARSERS ON {len(dataset_keys)} INPUTS")
        print("="*80)
        
        parser_results = {}
        
        for parser_name, parser in parsers_dict.items():
            print(f"\n\n{'#'*80}")
            print(f"# Testing: {parser_name}")
            print(f"{'#'*80}")
            
            results, metrics = self.test_dataset(parser, dataset_keys, parser_name)
            parser_results[parser_name] = {
                'results': results,
                'metrics': metrics
            }
        
        # Create comparison table
        self._display_comparison_table(parser_results, len(dataset_keys))
        
        return parser_results
    
    def _display_comparison_table(self, parser_results, num_tests):
        """Display side-by-side comparison of parsers"""
        
        print("\n" + "="*80)
        print(f"PARSER COMPARISON TABLE")
        print("="*80)
        
        print(f"\n{'Metric':<35} ", end='')
        for parser_name in parser_results.keys():
            print(f"{parser_name:<20}", end='')
        print()
        print("-" * (35 + 20 * len(parser_results)))
        
        # Metrics to compare
        metrics_to_show = [
            ('Avg Raw Accuracy (%)', 'raw_accuracy', lambda x: sum(x)/num_tests),
            ('Avg Adjusted Accuracy (%)', 'adjusted_accuracy', lambda x: sum(x)/num_tests),
            ('Total Hallucinations', 'hallucinated_locations', lambda x: sum(x)),
            ('Avg Time (s)', 'elapsed_time', lambda x: sum(x)/num_tests),
            ('Perfect Extractions', 'raw_accuracy', lambda x: sum(1 for acc in x if acc == 100.0)),
            ('Success Rate (%)', 'raw_accuracy', lambda x: sum(1 for acc in x if acc == 100.0)/num_tests*100),
        ]
        
        for metric_name, metric_key, aggregator in metrics_to_show:
            print(f"{metric_name:<35} ", end='')
            for parser_name, data in parser_results.items():
                value = aggregator(data['metrics'][metric_key])
                print(f"{value:<20.2f}", end='')
            print()
        
        print("\n")
    
    def export_results_to_json(self, results, output_path):
        """Export detailed results to JSON file"""
        
        # Convert results to JSON-serializable format
        export_data = []
        for result in results:
            export_data.append({
                'input_key': result['input_key'],
                'description': result['description'],
                'text': result['text'],
                'ground_truth': result['ideal'],
                'parser_output': result['predicted'],
                'metrics': result['comparison'],
                'elapsed_time': result['elapsed_time']
            })
        
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"✅ Results exported to: {output_path}")


def main():
    """Example usage"""
    
    # Initialize visualizer
    visualizer = ParserComparisonVisualizer(
        verbal_inputs_path='verbal_inputs_FULL.json',
        ground_truth_path='ground_truth.json',
        sar_data_path='sar_data.json'
    )
    
    # You would import your parser classes here
    # from your_parser_module import RuleBasedParser, EnhancedRuleBasedParser
    
    # Example: Test on different datasets
    test_sets = {
        'standard': [k for k in visualizer.verbal_inputs.keys() 
                    if 'complex' in k or 'simple' in k],
        'messy': [k for k in visualizer.verbal_inputs.keys() 
                 if 'messy_input' in k],
        'advanced_messy': [k for k in visualizer.verbal_inputs.keys() 
                          if 'advanced_messy' in k]
    }
    
    print("\n" + "="*80)
    print("AVAILABLE TEST SETS:")
    print("="*80)
    for set_name, keys in test_sets.items():
        print(f"  • {set_name:20s}: {len(keys)} test cases")
    
    # Example single test
    # parser = YourParser()
    # result = visualizer.test_single_input(parser, 'verbal_input_complex1')
    
    # Example full comparison
    # parsers = {
    #     'RuleBased': RuleBasedParser(...),
    #     'Enhanced': EnhancedRuleBasedParser(...)
    # }
    # comparison_results = visualizer.compare_parsers(parsers, test_sets['standard'])


if __name__ == "__main__":
    main()