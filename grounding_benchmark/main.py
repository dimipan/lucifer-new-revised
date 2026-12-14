import os
import argparse
from datetime import datetime
import json
import random
import time
import tiktoken
from classLogger import ResultLogger
from llm import DisasterResponseAssistant
from helper_functions import compare_ideal_and_predicted, load_sar_data, process_response, print_results, get_input_sequence, load_ideal_lists

# python3 script_name.py --model_name your_model_name
# e.g. python3 main.py --model_name llama3.2

def main():
    """
    Main function that orchestrates the disaster response system:
    - Loads configuration and initializes components
    - Processes random input files
    - Generates and evaluates responses
    - Logs results and prints summaries
    """

    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Disaster Response Assistant")
    parser.add_argument("--model_name", type=str, default="gemma2", help="Name of the LLM model to use")
    parser.add_argument("--run_number", type=int, required=True, help="Current run number (1-100)")
    parser.add_argument("--inputs", default="verbal_inputs_FULL.json", help="Report file of one regime")
    parser.add_argument("--sequence", default=None, help="JSON list of input keys, one per run number")
    parser.add_argument("--log", default="disaster_response_results_simple_format_trial_new_FULL-ALLIN.json",
                        help="JSON file that results are appended to")
    args = parser.parse_args()
    # Use the model name from arguments
    model_name = args.model_name

    # Configuration
    document_path = "sar_data.json"
    document_type = os.path.splitext(document_path)[1][1:]
    verbal_inputs_path = args.inputs
    # Load verbal inputs from JSON
    try:
        with open(verbal_inputs_path, 'r') as f:
            verbal_inputs = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Error: Could not find {verbal_inputs_path}")
    except json.JSONDecodeError:
        raise json.JSONDecodeError(f"Error: Invalid JSON format in {verbal_inputs_path}")
    
    ##
    # Generate deterministic input sequence for all 50 runs
    if args.sequence:
        with open(args.sequence) as f:
            input_sequence = json.load(f)
    else:
        input_sequence = get_input_sequence(verbal_inputs, 100) ## new line
    # Get the input for this specific run
    selected_key = input_sequence[args.run_number - 1]
    selected_input = verbal_inputs[selected_key]
    ##

    # Initialize components
    log_file = args.log
    logger = ResultLogger(log_file)
    assistant = DisasterResponseAssistant(document_path, document_type, model_name=model_name)
    encoding = tiktoken.encoding_for_model('gpt-3.5-turbo')

    # Load SAR data and create IDEAL_LISTS
    location_coords = load_sar_data("sar_data.json")

    # Load and populate IDEAL_LISTS
    # IDEAL_LISTS = load_ideal_lists("ground_truth.json", location_coords)


    # Define the IDEAL_LISTS using the coordinates from JSON
    IDEAL_LISTS = {
        "verbal_input_complex1": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "hospital": {"coordinates": location_coords["hospital"], "classification": "HAZ"},
                "train station": {"coordinates": location_coords["train station"], "classification": "HAZ"},
                "school": {"coordinates": location_coords["school"], "classification": "HAZ"},
                "mall": {"coordinates": location_coords["mall"], "classification": "POI"},
                "bank": {"coordinates": location_coords["bank"], "classification": "POI"},
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "POI"},
                "petrol station": {"coordinates": location_coords["petrol station"], "classification": "HAZ"},
                "bakery": {"coordinates": location_coords["bakery"], "classification": "POI"}
            }
        },
        "verbal_input_complex2": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "stadium": {"coordinates": location_coords["stadium"], "classification": "POI"},
                "medical clinic": {"coordinates": location_coords["medical clinic"], "classification": "POI"},
                "post office": {"coordinates": location_coords["post office"], "classification": "POI"},
                "hotel": {"coordinates": location_coords["hotel"], "classification": "POI"},
                "library": {"coordinates": location_coords["library"], "classification": "POI"},
                "bakery": {"coordinates": location_coords["bakery"], "classification": "HAZ"},
                "bus terminal": {"coordinates": location_coords["bus terminal"], "classification": "HAZ"},
                "technology hub": {"coordinates": location_coords["technology hub"], "classification": "HAZ"}
            }
        },
        "verbal_input_simple1": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "HAZ"},
                "petrol station": {"coordinates": location_coords["petrol station"], "classification": "HAZ"},
                "school": {"coordinates": location_coords["school"], "classification": "POI"}
            }
        },
        "verbal_input_simple2": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "bank": {"coordinates": location_coords["bank"], "classification": "POI"},
                "hospital": {"coordinates": location_coords["hospital"], "classification": "POI"},
                "mall": {"coordinates": location_coords["mall"], "classification": "HAZ"}
            }
        },
        "verbal_input_complex3": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "community center": {"coordinates": location_coords["community center"], "classification": "POI"},
                "cinema": {"coordinates": location_coords["cinema"], "classification": "POI"},
                "mosque": {"coordinates": location_coords["mosque"], "classification": "POI"},
                "power plant": {"coordinates": location_coords["power plant"], "classification": "HAZ"},
                "factory": {"coordinates": location_coords["factory"], "classification": "HAZ"},
                "warehouse": {"coordinates": location_coords["warehouse"], "classification": "HAZ"},
                "parking garage": {"coordinates": location_coords["parking garage"], "classification": "HAZ"}
            }
        },
        "verbal_input_complex4": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "sports center": {"coordinates": location_coords["sports center"], "classification": "POI"},
                "church": {"coordinates": location_coords["church"], "classification": "POI"},
                "temple": {"coordinates": location_coords["temple"], "classification": "POI"},
                "university": {"coordinates": location_coords["university"], "classification": "POI"},
                "water treatment plant": {"coordinates": location_coords["water treatment plant"], "classification": "HAZ"},
                "shopping center": {"coordinates": location_coords["shopping center"], "classification": "HAZ"}
            }
        },
        "verbal_input_simple3": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "convention center": {"coordinates": location_coords["convention center"], "classification": "POI"},
                "pharmacy": {"coordinates": location_coords["pharmacy"], "classification": "POI"},
                "recycling center": {"coordinates": location_coords["recycling center"], "classification": "HAZ"},
                "office building": {"coordinates": location_coords["office building"], "classification": "HAZ"}
            }
        },
        "verbal_input_simple4": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "gym": {"coordinates": location_coords["gym"], "classification": "POI"},
                "youth center": {"coordinates": location_coords["youth center"], "classification": "POI"},
                "senior center": {"coordinates": location_coords["senior center"], "classification": "POI"},
                "public market": {"coordinates": location_coords["public market"], "classification": "HAZ"},
                "daycare center": {"coordinates": location_coords["daycare center"], "classification": "HAZ"}
            }
        },
        "verbal_input_complex5": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "library": {"coordinates": location_coords["library"], "classification": "POI"},
                "community center": {"coordinates": location_coords["community center"], "classification": "POI"},
                "mosque": {"coordinates": location_coords["mosque"], "classification": "POI"},
                "stadium": {"coordinates": location_coords["stadium"], "classification": "POI"},
                "swimming pool": {"coordinates": location_coords["swimming pool"], "classification": "POI"},
                "pharmacy": {"coordinates": location_coords["pharmacy"], "classification": "POI"},
                "hotel": {"coordinates": location_coords["hotel"], "classification": "HAZ"},
                "factory": {"coordinates": location_coords["factory"], "classification": "HAZ"},
                "power plant": {"coordinates": location_coords["power plant"], "classification": "HAZ"}
            }
        },
        "verbal_input_complex6": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "park": {"coordinates": location_coords["park"], "classification": "POI"},
                "temple": {"coordinates": location_coords["temple"], "classification": "POI"},
                "shopping center": {"coordinates": location_coords["shopping center"], "classification": "POI"},
                "supermarket": {"coordinates": location_coords["supermarket"], "classification": "POI"},
                "post office": {"coordinates": location_coords["post office"], "classification": "POI"},
                "train station": {"coordinates": location_coords["train station"], "classification": "HAZ"},
                "petrol station": {"coordinates": location_coords["petrol station"], "classification": "HAZ"},
                "warehouse": {"coordinates": location_coords["warehouse"], "classification": "HAZ"},
                "school": {"coordinates": location_coords["school"], "classification": "HAZ"}
            }
        },
        "verbal_input_simple5": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "church": {"coordinates": location_coords["church"], "classification": "POI"},
                "daycare center": {"coordinates": location_coords["daycare center"], "classification": "POI"},
                "water treatment plant": {"coordinates": location_coords["water treatment plant"], "classification": "HAZ"},
                "technology hub": {"coordinates": location_coords["technology hub"], "classification": "HAZ"}
            }
        },
        "verbal_input_complex7": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "convention center": {"coordinates": location_coords["convention center"], "classification": "POI"},
                "university": {"coordinates": location_coords["university"], "classification": "POI"},
                "sports center": {"coordinates": location_coords["sports center"], "classification": "POI"},
                "cinema": {"coordinates": location_coords["cinema"], "classification": "POI"},
                "youth center": {"coordinates": location_coords["youth center"], "classification": "POI"},
                "medical clinic": {"coordinates": location_coords["medical clinic"], "classification": "POI"},
                "senior center": {"coordinates": location_coords["senior center"], "classification": "POI"},
                "office building": {"coordinates": location_coords["office building"], "classification": "HAZ"},
                "recycling center": {"coordinates": location_coords["recycling center"], "classification": "HAZ"},
                "bus terminal": {"coordinates": location_coords["bus terminal"], "classification": "HAZ"}
            }
        },
        "verbal_input_simple6": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "bakery": {"coordinates": location_coords["bakery"], "classification": "POI"},
                "police station": {"coordinates": location_coords["police station"], "classification": "POI"},
                "public market": {"coordinates": location_coords["public market"], "classification": "POI"},
                "parking garage": {"coordinates": location_coords["parking garage"], "classification": "HAZ"}
            }
        },
        "verbal_input_complex8": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "hospital": {"coordinates": location_coords["hospital"], "classification": "POI"},
                "mall": {"coordinates": location_coords["mall"], "classification": "POI"},
                "fire station": {"coordinates": location_coords["fire station"], "classification": "POI"},
                "police station": {"coordinates": location_coords["police station"], "classification": "POI"},
                "bank": {"coordinates": location_coords["bank"], "classification": "HAZ"},
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "HAZ"},
                "library": {"coordinates": location_coords["library"], "classification": "HAZ"},
                "factory": {"coordinates": location_coords["factory"], "classification": "HAZ"},
                "power plant": {"coordinates": location_coords["power plant"], "classification": "HAZ"}
            }
        },
        "messy_input_1": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "bakery": {"coordinates": location_coords["bakery"], "classification": "HAZ"},
                "school": {"coordinates": location_coords["school"], "classification": "POI"},
            }
        },
        "messy_input_2": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "HAZ"},
                "school": {"coordinates": location_coords["school"], "classification": "POI"},
                "petrol station": {"coordinates": location_coords["petrol station"], "classification": "HAZ"}
            }
        },
        "messy_input_3": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "mall": {"coordinates": location_coords["mall"], "classification": "HAZ"},
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "HAZ"},
                "bank": {"coordinates": location_coords["bank"], "classification": "POI"},
                "hospital": {"coordinates": location_coords["hospital"], "classification": "POI"}
            }
        },
        "messy_input_4": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "petrol station": {"coordinates": location_coords["petrol station"], "classification": "HAZ"},
                "school": {"coordinates": location_coords["school"], "classification": "POI"},
                "bank": {"coordinates": location_coords["bank"], "classification": "POI"}
            }
        },
        "messy_input_5": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "HAZ"},
                "petrol station": {"coordinates": location_coords["petrol station"], "classification": "HAZ"},
                "mall": {"coordinates": location_coords["mall"], "classification": "POI"}
            }
        },
        "messy_input_6": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "bank": {"coordinates": location_coords["bank"], "classification": "POI"},
                "bakery": {"coordinates": location_coords["bakery"], "classification": "HAZ"}
            }
        },
        "messy_input_7": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "hospital": {"coordinates": location_coords["hospital"], "classification": "HAZ"},
                "mall": {"coordinates": location_coords["mall"], "classification": "POI"},
                "school": {"coordinates": location_coords["school"], "classification": "HAZ"},
                "petrol station": {"coordinates": location_coords["petrol station"], "classification": "POI"},
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "POI"}
            }
        },
        "messy_input_8": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "bank": {"coordinates": location_coords["bank"], "classification": "HAZ"},
                "hospital": {"coordinates": location_coords["hospital"], "classification": "POI"},
                "school": {"coordinates": location_coords["school"], "classification": "POI"}
            }
        },
        "messy_input_9": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "POI"},
                "mall": {"coordinates": location_coords["mall"], "classification": "HAZ"},
                "bakery": {"coordinates": location_coords["bakery"], "classification": "POI"}
            }
        },
        "messy_input_10": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "school": {"coordinates": location_coords["school"], "classification": "POI"},
                "bank": {"coordinates": location_coords["bank"], "classification": "POI"},
                "petrol station": {"coordinates": location_coords["petrol station"], "classification": "HAZ"},
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "HAZ"}
            }
        },
        "advanced_messy_1": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "bakery": {"coordinates": location_coords["bakery"], "classification": "HAZ"}
            }
        },
        "advanced_messy_2": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "school": {"coordinates": location_coords["school"], "classification": "POI"},
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "HAZ"}
            }
        },
        "advanced_messy_3": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "bakery": {"coordinates": location_coords["bakery"], "classification": "HAZ"},
                "hospital": {"coordinates": location_coords["hospital"], "classification": "POI"}
            }
        },
        "advanced_messy_4": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "petrol station": {"coordinates": location_coords["petrol station"], "classification": "HAZ"},
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "POI"}
            }
        },
        "advanced_messy_5": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "school": {"coordinates": location_coords["school"], "classification": "POI"},
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "HAZ"},
                "petrol station": {"coordinates": location_coords["petrol station"], "classification": "HAZ"}
            }
        },
        "advanced_messy_6": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "hospital": {"coordinates": location_coords["hospital"], "classification": "POI"},
                "mall": {"coordinates": location_coords["mall"], "classification": "HAZ"}
            }
        },
        "advanced_messy_7": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "bank": {"coordinates": location_coords["bank"], "classification": "HAZ"},
                "bakery": {"coordinates": location_coords["bakery"], "classification": "HAZ"},
                "mall": {"coordinates": location_coords["mall"], "classification": "HAZ"}
            }
        },
        "advanced_messy_8": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "hospital": {"coordinates": location_coords["hospital"], "classification": "POI"},
                "mall": {"coordinates": location_coords["mall"], "classification": "POI"}
            }
        },
        "advanced_messy_9": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "school": {"coordinates": location_coords["school"], "classification": "POI"},
                "restaurant": {"coordinates": location_coords["restaurant"], "classification": "HAZ"}
            }
        },
        "advanced_messy_10": {
            "locations_in_the_map_and_the_corresponding_coordinates": {
                "mall": {"coordinates": location_coords["mall"], "classification": "HAZ"},
                "bakery": {"coordinates": location_coords["bakery"], "classification": "POI"},
                "bank": {"coordinates": location_coords["bank"], "classification": "POI"}
            }
        }
    }


    try:
        # # Select random input and process
        # selected_key = random.choice(list(verbal_inputs.keys()))
        # selected_input = verbal_inputs[selected_key]
        verbal_input = selected_input['content']
        
        # Print initial run details
        print("\n" + "="*50)
        print(f"Run number: {args.run_number}/100") ## new line
        print(f"Selected input: {selected_key}")
        print(f"Description: {selected_input['description']}")
        print("="*50 + "\n")
        
        print("Verbal input content:")
        print("-"*30)
        print(verbal_input)
        print("-"*30 + "\n")
        
        ideal_list = IDEAL_LISTS[selected_key]
        print(f"Using ideal list for: {selected_key}")
        print(f"Number of locations in ideal list: {len(ideal_list['locations_in_the_map_and_the_corresponding_coordinates'])}")
        
        # Generate and process response
        start_time = time.time()
        response = assistant.generate_response(verbal_input)
        processing_time = time.time() - start_time
        
        print("\nGenerated Response:")
        print(response)
        
        # Process response and get token count
        token_count = process_response(response, encoding)
        print(f"\nNumber of tokens: {token_count}")
        
        # Evaluate results
        ideal_data = ideal_list["locations_in_the_map_and_the_corresponding_coordinates"]
        comparison_result = compare_ideal_and_predicted(ideal_data, response['locs'])
        
        # Log results
        run_result = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'run_number': args.run_number, ## new line
            'input_file': selected_key,
            'model_name': assistant.model_name,
            'embedding_model': assistant.embedding_model,
            'token_count': token_count,
            'processing_time': processing_time,
            'response': response,
            'comparison_result': comparison_result
        }
        logger.add_result(run_result)
        
        # Print final results
        print_results(comparison_result, logger.get_summary())
    
    except FileNotFoundError as e:
        print(f"File error: {e}")
    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {str(e)}")
        import traceback
        print(traceback.format_exc())
    finally:
        print("\nProgram execution completed.")


if __name__ == '__main__':
    main()