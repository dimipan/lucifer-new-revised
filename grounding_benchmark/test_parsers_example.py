"""
Example script to test your RuleBasedParser and EnhancedRuleBasedParser
Shows detailed output comparison with ground truth
"""

import json
import re
from difflib import SequenceMatcher
from parser_comparison_detailed import ParserComparisonVisualizer


# Copy your RuleBasedParser class here
class RuleBasedParser:
    def __init__(self, sar_data_path, keywords_path):
        # Load location coordinates
        with open(sar_data_path, 'r') as f:
            data = json.load(f)
            self.location_coords = data["locations_in_the_map_and_the_corresponding_coordinates"]
        
        # Load keywords
        with open(keywords_path, 'r') as f:
            keywords = json.load(f)
            self.poi_keywords = set(keywords["keywords_for_points_of_interest"])
            self.hazard_keywords = set(keywords["keywords_for_danger_or_hazard"])
    
    def extract_locations(self, text):
        """Extract locations mentioned in text"""
        text_lower = text.lower()
        found_locations = []
        
        # Try to match known locations
        for location in self.location_coords.keys():
            # Simple substring matching
            if location.lower() in text_lower:
                found_locations.append(location)
        
        return found_locations
    
    def classify_location(self, text, location):
        """Classify if location is POI or HAZARD based on context"""
        # Get text around the location mention
        text_lower = text.lower()
        location_lower = location.lower()
        
        # Find location in text
        idx = text_lower.find(location_lower)
        if idx == -1:
            return None
        
        # Get context window (e.g., 100 chars before and after)
        start = max(0, idx - 100)
        end = min(len(text), idx + len(location) + 100)
        context = text_lower[start:end]
        
        # Count keyword matches
        poi_score = sum(1 for kw in self.poi_keywords if kw in context)
        hazard_score = sum(1 for kw in self.hazard_keywords if kw in context)
        
        # Classification logic
        if hazard_score > poi_score:
            return "HAZ"
        elif poi_score > hazard_score:
            return "POI"
        else:
            return None  # Ambiguous
    
    def parse(self, verbal_input):
        """Main parsing function"""
        results = []
        
        # Extract locations
        locations = self.extract_locations(verbal_input)
        
        # Classify each location
        for location in locations:
            category = self.classify_location(verbal_input, location)
            
            if category:
                results.append({
                    "location": location,
                    "category": category,
                    "coordinates": self.location_coords[location]
                })
        
        return results


# Copy your EnhancedRuleBasedParser class here
class EnhancedRuleBasedParser(RuleBasedParser):
    def __init__(self, sar_data_path, keywords_path):
        super().__init__(sar_data_path, keywords_path)
        
        # Negation patterns
        self.negation_patterns = [
            r'\b(no|not|never|without|avoid|stay away|stay clear)\b',
            r'\b(wait|mistake|wrong|incorrect)\b'
        ]
    
    def handle_negations(self, text):
        """Basic negation handling"""
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        
        processed_sentences = []
        for sent in sentences:
            # Check if sentence contains negation
            has_negation = any(re.search(pattern, sent, re.IGNORECASE) 
                             for pattern in self.negation_patterns)
            
            if has_negation:
                # Mark this sentence as containing corrections/negations
                processed_sentences.append((sent, True))
            else:
                processed_sentences.append((sent, False))
        
        return processed_sentences
    
    def fuzzy_match_location(self, word, threshold=0.8):
        """Fuzzy matching for misspelled locations"""
        best_match = None
        best_score = 0
        
        for location in self.location_coords.keys():
            score = SequenceMatcher(None, word.lower(), location.lower()).ratio()
            if score > best_score and score >= threshold:
                best_score = score
                best_match = location
        
        return best_match
    
    def parse(self, verbal_input):
        """Enhanced parsing with negation handling"""
        results = []
        
        # Handle negations first
        sentences = self.handle_negations(verbal_input)
        
        # Process non-negated sentences
        for sentence, is_negated in sentences:
            if not is_negated:
                # Extract and classify locations from this sentence
                locations = self.extract_locations(sentence)
                
                for location in locations:
                    category = self.classify_location(sentence, location)
                    
                    if category:
                        results.append({
                            "location": location,
                            "category": category,
                            "coordinates": self.location_coords[location]
                        })
        
        return results


def test_single_case():
    """Test a single case to see detailed output"""
    
    print("\n" + "="*80)
    print("SINGLE TEST CASE EXAMPLE")
    print("="*80)
    
    # Initialize visualizer
    visualizer = ParserComparisonVisualizer(
        verbal_inputs_path='verbal_inputs_FULL.json',
        ground_truth_path='ground_truth.json',
        sar_data_path='sar_data.json'
    )
    
    # Initialize parser
    parser = EnhancedRuleBasedParser('sar_data.json', 'info_for_parser.json')
    
    # Test on a single input
    result = visualizer.test_single_input(parser, 'verbal_input_simple1', verbose=True)
    
    return result


def test_standard_dataset():
    """Test on standard inputs"""
    
    print("\n" + "="*80)
    print("TESTING ON STANDARD DATASET")
    print("="*80)
    
    # Initialize visualizer
    visualizer = ParserComparisonVisualizer(
        verbal_inputs_path='verbal_inputs_FULL.json',
        ground_truth_path='ground_truth.json',
        sar_data_path='sar_data.json'
    )
    
    # Get standard test cases
    standard_keys = [k for k in visualizer.verbal_inputs.keys() 
                    if 'complex' in k or 'simple' in k]
    
    # Initialize parser
    parser = EnhancedRuleBasedParser('sar_data.json', 'info_for_parser.json')
    
    # Run tests
    results, metrics = visualizer.test_dataset(parser, standard_keys, 
                                               parser_name="EnhancedRuleBasedParser")
    
    return results, metrics


def test_messy_dataset():
    """Test on messy inputs"""
    
    print("\n" + "="*80)
    print("TESTING ON MESSY DATASET")
    print("="*80)
    
    # Initialize visualizer
    visualizer = ParserComparisonVisualizer(
        verbal_inputs_path='verbal_inputs_FULL.json',
        ground_truth_path='ground_truth.json',
        sar_data_path='sar_data.json'
    )
    
    # Get messy test cases
    messy_keys = [k for k in visualizer.verbal_inputs.keys() 
                 if 'messy_input' in k]
    
    # Initialize parser
    parser = EnhancedRuleBasedParser('sar_data.json', 'info_for_parser.json')
    
    # Run tests
    results, metrics = visualizer.test_dataset(parser, messy_keys, 
                                               parser_name="EnhancedRuleBasedParser")
    
    return results, metrics


def compare_both_parsers():
    """Compare both parsers side by side"""
    
    print("\n" + "="*80)
    print("COMPARING BOTH PARSERS")
    print("="*80)
    
    # Initialize visualizer
    visualizer = ParserComparisonVisualizer(
        verbal_inputs_path='verbal_inputs_FULL.json',
        ground_truth_path='ground_truth.json',
        sar_data_path='sar_data.json'
    )
    
    # Get test cases (let's use standard for comparison)
    standard_keys = [k for k in visualizer.verbal_inputs.keys() 
                    if 'complex' in k or 'simple' in k]
    
    # Initialize both parsers
    parsers = {
        'RuleBased': RuleBasedParser('sar_data.json', 'info_for_parser.json'),
        'EnhancedRuleBased': EnhancedRuleBasedParser('sar_data.json', 'info_for_parser.json')
    }
    
    # Compare
    comparison_results = visualizer.compare_parsers(parsers, standard_keys)
    
    return comparison_results


def compare_on_all_datasets():
    """Compare parsers on all three datasets"""
    
    # Initialize visualizer
    visualizer = ParserComparisonVisualizer(
        verbal_inputs_path='verbal_inputs_FULL.json',
        ground_truth_path='ground_truth.json',
        sar_data_path='sar_data.json'
    )
    
    # Define test sets
    test_sets = {
        'standard': [k for k in visualizer.verbal_inputs.keys() 
                    if 'complex' in k or 'simple' in k],
        'messy': [k for k in visualizer.verbal_inputs.keys() 
                 if 'messy_input' in k],
        'advanced_messy': [k for k in visualizer.verbal_inputs.keys() 
                          if 'advanced_messy' in k]
    }
    
    # Initialize both parsers
    parsers = {
        'RuleBased': RuleBasedParser('sar_data.json', 'info_for_parser.json'),
        'EnhancedRuleBased': EnhancedRuleBasedParser('sar_data.json', 'info_for_parser.json')
    }
    
    all_results = {}
    
    # Test on each dataset
    for dataset_name, dataset_keys in test_sets.items():
        print("\n\n" + "#"*80)
        print(f"# DATASET: {dataset_name.upper()}")
        print("#"*80)
        
        results = visualizer.compare_parsers(parsers, dataset_keys)
        all_results[dataset_name] = results
    
    return all_results


if __name__ == "__main__":
    
    # Choose which test to run:
    
    # Option 1: Test single case (good for debugging)
    # test_single_case()
    
    # Option 2: Test standard dataset with one parser
    # test_standard_dataset()
    
    # Option 3: Test messy dataset with one parser
    # test_messy_dataset()
    
    # Option 4: Compare both parsers on standard dataset
    # compare_both_parsers()
    
    # Option 5: Compare both parsers on ALL datasets (comprehensive)
    compare_on_all_datasets()