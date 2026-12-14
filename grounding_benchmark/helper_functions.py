import json

# Compare ideal and predicted locations with penalties for hallucinated locations.
# ...existing code...
def compare_ideal_and_predicted(ideal, predicted):
    """
    Compare predicted locations against ideal locations with penalties for hallucinated locations.
    Normalizes names (underscores, punctuation, casing, unicode) and uses a fuzzy-match fallback.
    """
    import re
    import unicodedata
    from difflib import SequenceMatcher

    def normalize_name(name: str) -> str:
        if not isinstance(name, str):
            return ""
        # Unicode normalize, drop diacritics
        name = unicodedata.normalize("NFKD", name)
        name = name.encode("ascii", "ignore").decode("ascii")
        name = name.lower()
        # replace common separators with space
        name = name.replace("_", " ").replace("-", " ")
        # remove punctuation (keep alphanum and spaces)
        name = re.sub(r"[^a-z0-9\s]", "", name)
        # collapse whitespace
        name = re.sub(r"\s+", " ", name).strip()
        return name

    def best_fuzzy_match(key, candidates, min_ratio=0.75):
        best = None
        best_ratio = 0.0
        for cand in candidates:
            ratio = SequenceMatcher(None, key, cand).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best = cand
        return (best, best_ratio) if best_ratio >= min_ratio else (None, best_ratio)

    total_locations = len(ideal)
    correct_locations = 0
    correct_classifications = 0
    correct_coordinates = 0

    errors = {
        "missing_locations": [],
        "hallucinated_locations": [],
        "classification_errors": [],
        "coordinate_errors": []
    }

    # Build normalized mapping for ideal locations
    ideal_case_mapping = {}
    for loc, data in ideal.items():
        norm = normalize_name(loc)
        # if collision on normalized key, prefer original key but keep both in a list (simple strategy)
        if norm in ideal_case_mapping:
            # convert to list of candidates
            existing = ideal_case_mapping[norm]
            if isinstance(existing, list):
                existing.append((loc, data))
            else:
                ideal_case_mapping[norm] = [existing, (loc, data)]
        else:
            ideal_case_mapping[norm] = (loc, data)

    matched_ideal_locations = {k: False for k in ideal_case_mapping}
    hallucinated_count = 0

    # Set of normalized ideal keys for fuzzy search
    ideal_norm_keys = list(ideal_case_mapping.keys())

    for pred_loc in predicted:
        pred_raw = pred_loc.get("location", "")
        pred_cat = pred_loc.get("category", "")
        pred_norm = normalize_name(pred_raw)

        matched_ideal = None

        # direct normalized match
        if pred_norm in ideal_case_mapping:
            matched_ideal = (pred_norm, ) + (ideal_case_mapping[pred_norm] if isinstance(ideal_case_mapping[pred_norm], tuple) else ideal_case_mapping[pred_norm][0])
            # Note: if stored as list we take the first candidate (could be extended)
            if isinstance(ideal_case_mapping[pred_norm], list):
                # pick the first tuple (loc, data)
                original_loc, ideal_data = ideal_case_mapping[pred_norm][0]
                matched_ideal = (pred_norm, original_loc, ideal_data)
            else:
                original_loc, ideal_data = ideal_case_mapping[pred_norm]
                matched_ideal = (pred_norm, original_loc, ideal_data)
        else:
            # fuzzy fallback
            best_key, ratio = best_fuzzy_match(pred_norm, ideal_norm_keys, min_ratio=0.8)
            if best_key:
                entry = ideal_case_mapping[best_key]
                if isinstance(entry, list):
                    original_loc, ideal_data = entry[0]
                else:
                    original_loc, ideal_data = entry
                matched_ideal = (best_key, original_loc, ideal_data)

        if matched_ideal:
            ideal_loc_lower, original_loc, ideal_data = matched_ideal
            if not matched_ideal_locations[ideal_loc_lower]:
                matched_ideal_locations[ideal_loc_lower] = True
                correct_locations += 1

                if pred_cat == ideal_data["classification"]:
                    correct_classifications += 1
                else:
                    errors["classification_errors"].append({
                        "location": original_loc,
                        "predicted": pred_cat,
                        "expected": ideal_data["classification"]
                    })
        else:
            hallucinated_count += 1
            errors["hallucinated_locations"].append({
                "location": pred_raw,
                "predicted": {"classification": pred_cat}
            })

    # missing locations
    for ideal_loc_lower, was_matched in matched_ideal_locations.items():
        if not was_matched:
            entry = ideal_case_mapping[ideal_loc_lower]
            if isinstance(entry, list):
                original_loc, ideal_data = entry[0]
            else:
                original_loc, ideal_data = entry
            errors["missing_locations"].append({
                "location": original_loc,
                "expected": {"classification": ideal_data["classification"]}
            })

    total_possible_points = total_locations * 2
    points_earned = correct_locations + correct_classifications
    print(f"accuracy: {(points_earned / total_possible_points) * 100}")
    hallucination_penalty = hallucinated_count * 2
    adjusted_points = max(0, points_earned - hallucination_penalty)
    adjusted_accuracy = (adjusted_points / total_possible_points) * 100 if total_possible_points > 0 else 0
    print(f"adjusted accuracy: {adjusted_accuracy}")

    return {
        "total_locations": total_locations,
        "correct_locations": correct_locations,
        "correct_classifications": correct_classifications,
        "hallucinated_locations": hallucinated_count,
        "raw_accuracy": (points_earned / total_possible_points) * 100 if total_possible_points > 0 else 0,
        "adjusted_accuracy": adjusted_accuracy,
        "errors": errors,
        "error_summary": {
            "total_errors": len(errors["missing_locations"]) +
                            hallucinated_count +
                            len(errors["classification_errors"]) +
                            len(errors["coordinate_errors"]),
            "missing_locations_count": len(errors["missing_locations"]),
            "hallucinated_locations_count": hallucinated_count,
            "classification_error_count": len(errors["classification_errors"]),
            "coordinate_error_count": len(errors["coordinate_errors"])
        }
    }



# "Load Search and Rescue (SAR) data from a JSON file.
def load_sar_data(filepath):
    """Load SAR data from JSON file."""
    with open(filepath, 'r') as f:
        sar_data = json.load(f)
        return sar_data["locations_in_the_map_and_the_corresponding_coordinates"]

# Process the LLM response and count tokens using specified encoding.
def process_response(response, encoding):
    """Process and analyze the response."""
    tokens = encoding.encode(json.dumps(response))
    token_count = len(tokens)
    return token_count


# Print evaluation results and overall summary of all runs.
def print_results(comparison_result, summary):
    """Print evaluation results and summary."""
    print("\nEvaluation Results:")
    print("="*50)
    for key, value in comparison_result.items():
        print(f"{key.replace('_', ' ').title()}: {value}")
    print("="*50)

    print("\nOverall Summary of All Runs:")
    print("="*50)
    print(json.dumps(summary, indent=2))
    print("="*50)


def get_input_sequence(verbal_inputs, num_runs):
    """
    Generate a deterministic sequence of input keys for the specified number of runs.
    Uses a fixed seed for reproducibility across different model runs.
    """
    import random
    # Use a fixed seed for reproducibility
    random.seed(345)
    input_keys = list(verbal_inputs.keys())
    # Generate sequence by randomly selecting from available inputs
    sequence = [random.choice(input_keys) for _ in range(num_runs)]
    return sequence


def load_ideal_lists(ideal_lists_path, location_coords):
    """
    Load IDEAL_LISTS from JSON and populate with coordinates
    """
    try:
        with open(ideal_lists_path, 'r') as f:
            ideal_lists = json.load(f)   
        # Populate coordinates from location_coords
        for scenario in ideal_lists.values():
            for location in scenario["locations_in_the_map_and_the_corresponding_coordinates"].keys():
                scenario["locations_in_the_map_and_the_corresponding_coordinates"][location]["coordinates"] = location_coords[location]
        return ideal_lists
    except FileNotFoundError:
        raise FileNotFoundError(f"Error: Could not find {ideal_lists_path}")
    except json.JSONDecodeError:
        raise json.JSONDecodeError(f"Error: Invalid JSON format in {ideal_lists_path}")
