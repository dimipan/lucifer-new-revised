"""
FLAIR NER-based Parser for LUCIFER Baseline Comparison

This parser uses FLAIR (state-of-the-art NER) combined with keyword-based classification.
It represents a modern NLP baseline that's stronger than rule-based but lighter than LLMs.

Installation:
    pip install flair --break-system-packages

Citation:
    Akbik et al. (2018). "Contextual String Embeddings for Sequence Labeling"
    https://github.com/flairNLP/flair
"""

import json
from typing import List, Dict
from difflib import SequenceMatcher


class FlairNERParser:
    """
    FLAIR-based NER parser with keyword classification.
    
    This represents a stronger baseline than rule-based approaches:
    - Uses pre-trained NER model for location extraction
    - Combines with keyword-based classification (same as rule-based for fairness)
    - More robust to typos, variations, context
    """
    
    def __init__(self, sar_data_path, keywords_path):
        print("🔧 Initializing FLAIR NER Parser...")
        
        # Load location coordinates
        with open(sar_data_path, 'r') as f:
            data = json.load(f)
            self.location_coords = data["locations_in_the_map_and_the_corresponding_coordinates"]
        
        # Load keywords
        with open(keywords_path, 'r') as f:
            keywords = json.load(f)
            self.poi_keywords = set(keywords["keywords_for_points_of_interest"])
            self.hazard_keywords = set(keywords["keywords_for_danger_or_hazard"])
        
        # Initialize FLAIR NER model
        try:
            from flair.data import Sentence
            from flair.nn import Classifier
            
            print("   Loading FLAIR NER model (this may take a moment)...")
            # Load pre-trained NER model
            # Options: 'ner', 'ner-fast', 'ner-large'
            self.tagger = Classifier.load('ner-fast')
            self.Sentence = Sentence
            print("   ✅ FLAIR NER model loaded successfully!")
            
        except ImportError:
            print("   ❌ ERROR: FLAIR not installed!")
            print("   Install with: pip install flair --break-system-packages")
            raise
        except Exception as e:
            print(f"   ❌ ERROR loading FLAIR: {e}")
            raise
    
    def extract_locations_with_ner(self, text: str) -> List[str]:
        """
        Extract location entities using FLAIR NER.
        Returns both exact matches and fuzzy matches with known locations.
        """
        # Create a sentence object
        sentence = self.Sentence(text)
        
        # Run NER prediction
        self.tagger.predict(sentence)
        
        # Extract location entities (LOC tag)
        ner_locations = []
        for entity in sentence.get_spans('ner'):
            if entity.tag in ['LOC', 'GPE', 'FAC', 'ORG']:  # Location-related tags
                ner_locations.append(entity.text)
        
        # Match extracted entities to known locations
        matched_locations = set()
        
        for ner_loc in ner_locations:
            # Try exact match (case-insensitive)
            for known_loc in self.location_coords.keys():
                if self._fuzzy_match(ner_loc, known_loc, threshold=0.75):
                    matched_locations.add(known_loc)
                    break
        
        # Also do direct substring matching as fallback (like rule-based)
        text_lower = text.lower()
        for location in self.location_coords.keys():
            if location.lower() in text_lower:
                matched_locations.add(location)
        
        return list(matched_locations)
    
    def _fuzzy_match(self, str1: str, str2: str, threshold: float = 0.75) -> bool:
        """Fuzzy string matching"""
        ratio = SequenceMatcher(None, str1.lower(), str2.lower()).ratio()
        return ratio >= threshold
    
    def classify_location(self, text: str, location: str) -> str:
        """
        Classify location as POI or HAZ using keyword-based approach.
        (Same logic as rule-based for fair comparison - only NER differs)
        """
        text_lower = text.lower()
        location_lower = location.lower()
        
        # Find location in text
        idx = text_lower.find(location_lower)
        if idx == -1:
            # If not found directly, location might be from NER extraction
            # Use full text as context
            context = text_lower
        else:
            # Get context window around location
            start = max(0, idx - 100)
            end = min(len(text), idx + len(location) + 100)
            context = text_lower[start:end]
        
        # Count keyword matches in context
        poi_score = sum(1 for kw in self.poi_keywords if kw in context)
        hazard_score = sum(1 for kw in self.hazard_keywords if kw in context)
        
        # Classification logic
        if hazard_score > poi_score:
            return "HAZ"
        elif poi_score > hazard_score:
            return "POI"
        else:
            # Ambiguous - default to HAZ (conservative for safety)
            return "HAZ"
    
    def parse(self, verbal_input: str) -> List[Dict]:
        """
        Main parsing function compatible with comparison framework.
        
        Returns:
            List of dicts with format:
            [
                {
                    "location": str,
                    "category": "POI" or "HAZ",
                    "coordinates": [x, y]
                },
                ...
            ]
        """
        results = []
        
        # Step 1: Extract locations using FLAIR NER
        locations = self.extract_locations_with_ner(verbal_input)
        
        # Step 2: Classify each location
        for location in locations:
            category = self.classify_location(verbal_input, location)
            
            if category:
                results.append({
                    "location": location,
                    "category": category,
                    "coordinates": self.location_coords[location]
                })
        
        return results


class SpacyNERParser:
    """
    Alternative: spaCy-based NER parser.
    
    Uncomment and use this if you prefer spaCy over FLAIR.
    spaCy is faster but may need custom training for best results.
    
    Installation:
        pip install spacy --break-system-packages
        python -m spacy download en_core_web_lg
    """
    
    def __init__(self, sar_data_path, keywords_path):
        print("🔧 Initializing spaCy NER Parser...")
        
        # Load location coordinates
        with open(sar_data_path, 'r') as f:
            data = json.load(f)
            self.location_coords = data["locations_in_the_map_and_the_corresponding_coordinates"]
        
        # Load keywords
        with open(keywords_path, 'r') as f:
            keywords = json.load(f)
            self.poi_keywords = set(keywords["keywords_for_points_of_interest"])
            self.hazard_keywords = set(keywords["keywords_for_danger_or_hazard"])
        
        # Initialize spaCy
        try:
            import spacy
            print("   Loading spaCy NER model...")
            # Load large English model
            self.nlp = spacy.load('en_core_web_lg')
            print("   ✅ spaCy NER model loaded successfully!")
            
        except ImportError:
            print("   ❌ ERROR: spaCy not installed!")
            print("   Install with: pip install spacy --break-system-packages")
            print("   Then: python -m spacy download en_core_web_lg")
            raise
        except OSError:
            print("   ❌ ERROR: spaCy model 'en_core_web_lg' not found!")
            print("   Install with: python -m spacy download en_core_web_lg")
            raise
    
    def extract_locations_with_ner(self, text: str) -> List[str]:
        """Extract location entities using spaCy NER"""
        doc = self.nlp(text)
        
        # Extract location entities
        ner_locations = []
        for ent in doc.ents:
            if ent.label_ in ['GPE', 'LOC', 'FAC', 'ORG']:
                ner_locations.append(ent.text)
        
        # Match to known locations
        matched_locations = set()
        
        for ner_loc in ner_locations:
            for known_loc in self.location_coords.keys():
                if self._fuzzy_match(ner_loc, known_loc, threshold=0.75):
                    matched_locations.add(known_loc)
                    break
        
        # Fallback: direct substring matching
        text_lower = text.lower()
        for location in self.location_coords.keys():
            if location.lower() in text_lower:
                matched_locations.add(location)
        
        return list(matched_locations)
    
    def _fuzzy_match(self, str1: str, str2: str, threshold: float = 0.75) -> bool:
        """Fuzzy string matching"""
        ratio = SequenceMatcher(None, str1.lower(), str2.lower()).ratio()
        return ratio >= threshold
    
    def classify_location(self, text: str, location: str) -> str:
        """Classify location using keyword-based approach"""
        text_lower = text.lower()
        location_lower = location.lower()
        
        idx = text_lower.find(location_lower)
        if idx == -1:
            context = text_lower
        else:
            start = max(0, idx - 100)
            end = min(len(text), idx + len(location) + 100)
            context = text_lower[start:end]
        
        poi_score = sum(1 for kw in self.poi_keywords if kw in context)
        hazard_score = sum(1 for kw in self.hazard_keywords if kw in context)
        
        if hazard_score > poi_score:
            return "HAZ"
        elif poi_score > hazard_score:
            return "POI"
        else:
            return "HAZ"
    
    def parse(self, verbal_input: str) -> List[Dict]:
        """Main parsing function"""
        results = []
        
        locations = self.extract_locations_with_ner(verbal_input)
        
        for location in locations:
            category = self.classify_location(verbal_input, location)
            
            if category:
                results.append({
                    "location": location,
                    "category": category,
                    "coordinates": self.location_coords[location]
                })
        
        return results


# Test the parser
if __name__ == "__main__":
    print("\n" + "="*80)
    print("Testing FLAIR NER Parser")
    print("="*80 + "\n")
    
    # Initialize parser
    parser = FlairNERParser('sar_data.json', 'info_for_parser.json')
    
    # Test input
    test_input = "The hospital has severe structural damage. The mall is our command post with emergency supplies."
    
    print(f"Input: {test_input}\n")
    
    # Parse
    results = parser.parse(test_input)
    
    print(f"Extracted {len(results)} locations:")
    for result in results:
        print(f"  • {result['location']:20s} → {result['category']}")