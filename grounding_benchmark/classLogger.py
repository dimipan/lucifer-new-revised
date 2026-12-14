import json
from datetime import datetime

## A class for logging and managing results from disaster response analysis, including saving to JSON and generating summaries.
class ResultLogger:
    # def __init__(self, log_file='disaster_response_results.json'):
    def __init__(self, log_file):
        self.log_file = log_file
        self.results = self._load_existing_results()

    def _load_existing_results(self):
        try:
            with open(self.log_file, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def add_result(self, result):
        self.results.append(result)
        self._save_results()

    def _save_results(self):
        with open(self.log_file, 'w') as f:
            json.dump(self.results, f, indent=2)

    def get_summary(self):
        if not self.results:
            return "No results recorded yet."

        summary = {
            'total_runs': len(self.results),
            'runs_per_file': {},
            'average_raw_accuracy': 0,
            'average_adjusted_accuracy': 0,
            'best_adjusted_accuracy': 0,
            'worst_adjusted_accuracy': 100,
            'average_hallucinated_locations': 0,
            'total_hallucinated_locations': 0,
            'total_success_count': 0,  # New field
            'total_success_rate': 0    # New field
        }

        total_raw_accuracy = 0
        total_adjusted_accuracy = 0
        total_hallucinated = 0
        total_successes = 0  # New counter

        for result in self.results:
            file_name = result['input_file']
            comparison = result['comparison_result']
            
            # Get both raw and adjusted accuracy
            raw_accuracy = comparison.get('raw_accuracy', 0)
            adjusted_accuracy = comparison.get('adjusted_accuracy', 0)
            hallucinated_count = comparison.get('hallucinated_locations', 0)
            total_success = comparison.get('total_success', False)  # New field

            # Update runs per file
            summary['runs_per_file'][file_name] = summary['runs_per_file'].get(file_name, 0) + 1

            # Update accuracy metrics
            total_raw_accuracy += raw_accuracy
            total_adjusted_accuracy += adjusted_accuracy
            total_hallucinated += hallucinated_count
            if total_success:  # New counter update
                total_successes += 1

            # Update best/worst adjusted accuracy
            summary['best_adjusted_accuracy'] = max(summary['best_adjusted_accuracy'], adjusted_accuracy)
            summary['worst_adjusted_accuracy'] = min(summary['worst_adjusted_accuracy'], adjusted_accuracy)

        # Calculate averages
        num_results = len(self.results)
        summary['average_raw_accuracy'] = total_raw_accuracy / num_results
        summary['average_adjusted_accuracy'] = total_adjusted_accuracy / num_results
        summary['average_hallucinated_locations'] = total_hallucinated / num_results
        summary['total_hallucinated_locations'] = total_hallucinated
        summary['total_success_count'] = total_successes
        summary['total_success_rate'] = (total_successes / num_results) * 100 if num_results > 0 else 0
    
        return summary

    def add_error(self, error_message):
        """Add an error entry to the results"""
        error_result = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'error': error_message,
            'type': 'error'
        }
        self.add_result(error_result)