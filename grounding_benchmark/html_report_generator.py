"""
HTML Report Generator for Parser Comparison Results
Generates a nice visual HTML report from parser test results
"""

from datetime import datetime


def generate_html_report(parser_results, output_path='parser_comparison_report.html'):
    """Generate an HTML report from parser comparison results"""
    
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Parser Comparison Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            border-left: 4px solid #3498db;
            padding-left: 15px;
        }}
        h3 {{
            color: #555;
            margin-top: 20px;
        }}
        .metadata {{
            color: #7f8c8d;
            font-size: 0.9em;
            margin-bottom: 30px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        th {{
            background-color: #3498db;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: 600;
        }}
        td {{
            padding: 10px 12px;
            border-bottom: 1px solid #ecf0f1;
        }}
        tr:hover {{
            background-color: #f8f9fa;
        }}
        .test-case {{
            background-color: #f8f9fa;
            padding: 20px;
            margin: 20px 0;
            border-radius: 8px;
            border-left: 4px solid #3498db;
        }}
        .verbal-input {{
            background-color: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            margin: 10px 0;
            font-family: 'Courier New', monospace;
            white-space: pre-wrap;
        }}
        .correct {{
            color: #27ae60;
            font-weight: bold;
        }}
        .error {{
            color: #e74c3c;
            font-weight: bold;
        }}
        .warning {{
            color: #f39c12;
            font-weight: bold;
        }}
        .location-list {{
            margin: 10px 0;
            padding-left: 20px;
        }}
        .location-item {{
            padding: 5px 0;
            font-family: 'Courier New', monospace;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .metric-card {{
            background-color: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            border-top: 3px solid #3498db;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        .metric-value {{
            font-size: 2em;
            font-weight: bold;
            color: #2c3e50;
        }}
        .metric-label {{
            color: #7f8c8d;
            font-size: 0.9em;
            margin-top: 5px;
        }}
        .summary-table {{
            background-color: white;
        }}
        .good {{
            background-color: #d4edda;
        }}
        .medium {{
            background-color: #fff3cd;
        }}
        .bad {{
            background-color: #f8d7da;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 Parser Comparison Report</h1>
        <div class="metadata">
            Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br>
            Test Framework: LUCIFER Context Extractor Evaluation
        </div>
"""
    
    # Overview section
    html += """
        <h2>📊 Overview</h2>
        <div class="metrics-grid">
"""
    
    # Calculate overall metrics for each parser
    for parser_name, data in parser_results.items():
        metrics = data['metrics']
        num_tests = len(metrics['raw_accuracy'])
        avg_accuracy = sum(metrics['raw_accuracy']) / num_tests
        avg_time = sum(metrics['elapsed_time']) / num_tests
        total_hallucinations = sum(metrics['hallucinated_locations'])
        perfect_count = sum(1 for acc in metrics['raw_accuracy'] if acc == 100.0)
        
        html += f"""
            <div class="metric-card">
                <h3>{parser_name}</h3>
                <div class="metric-value">{avg_accuracy:.1f}%</div>
                <div class="metric-label">Average Accuracy</div>
                <hr>
                <div style="margin-top: 15px;">
                    <strong>Perfect Extractions:</strong> {perfect_count}/{num_tests}<br>
                    <strong>Avg Time:</strong> {avg_time:.3f}s<br>
                    <strong>Total Hallucinations:</strong> {total_hallucinations}
                </div>
            </div>
"""
    
    html += """
        </div>
"""
    
    # Comparison table
    html += """
        <h2>📈 Detailed Comparison</h2>
        <table class="summary-table">
            <tr>
                <th>Parser</th>
                <th>Avg Raw Accuracy</th>
                <th>Avg Adjusted Accuracy</th>
                <th>Avg Time (s)</th>
                <th>Total Hallucinations</th>
                <th>Perfect Extractions</th>
                <th>Success Rate</th>
            </tr>
"""
    
    for parser_name, data in parser_results.items():
        metrics = data['metrics']
        num_tests = len(metrics['raw_accuracy'])
        
        avg_raw = sum(metrics['raw_accuracy']) / num_tests
        avg_adj = sum(metrics['adjusted_accuracy']) / num_tests
        avg_time = sum(metrics['elapsed_time']) / num_tests
        total_hall = sum(metrics['hallucinated_locations'])
        perfect = sum(1 for acc in metrics['raw_accuracy'] if acc == 100.0)
        success_rate = (perfect / num_tests) * 100
        
        # Color code based on accuracy
        row_class = 'good' if avg_raw >= 80 else ('medium' if avg_raw >= 50 else 'bad')
        
        html += f"""
            <tr class="{row_class}">
                <td><strong>{parser_name}</strong></td>
                <td>{avg_raw:.2f}%</td>
                <td>{avg_adj:.2f}%</td>
                <td>{avg_time:.3f}</td>
                <td>{total_hall}</td>
                <td>{perfect}/{num_tests}</td>
                <td>{success_rate:.1f}%</td>
            </tr>
"""
    
    html += """
        </table>
"""
    
    # Individual test cases
    html += """
        <h2>🔍 Individual Test Cases</h2>
"""
    
    # Show first parser's detailed results
    first_parser = list(parser_results.keys())[0]
    results = parser_results[first_parser]['results']
    
    for result in results:
        input_key = result['input_key']
        description = result['description']
        text = result['text']
        ideal = result['ideal']
        predicted = result['predicted']
        comparison = result['comparison']
        elapsed_time = result['elapsed_time']
        
        # Determine status class
        if comparison['raw_accuracy'] == 100.0:
            status_class = "correct"
            status_icon = "✅"
        elif comparison['raw_accuracy'] >= 50:
            status_class = "warning"
            status_icon = "⚠️"
        else:
            status_class = "error"
            status_icon = "❌"
        
        html += f"""
        <div class="test-case">
            <h3>{status_icon} {input_key}</h3>
            <p><strong>Description:</strong> {description}</p>
            <p><strong>Accuracy:</strong> <span class="{status_class}">{comparison['raw_accuracy']:.2f}%</span> | 
               <strong>Time:</strong> {elapsed_time:.3f}s | 
               <strong>Hallucinations:</strong> {comparison['hallucinated_locations']}</p>
            
            <p><strong>Verbal Input:</strong></p>
            <div class="verbal-input">{text}</div>
            
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 15px;">
                <div>
                    <h4>Expected ({len(ideal)} locations):</h4>
                    <div class="location-list">
"""
        
        for location, data in ideal.items():
            html += f"""
                        <div class="location-item">• {location} → {data['classification']}</div>
"""
        
        html += """
                    </div>
                </div>
                <div>
                    <h4>Extracted ({len(predicted)} locations):</h4>
                    <div class="location-list">
"""
        
        if predicted:
            for item in predicted:
                html += f"""
                        <div class="location-item">• {item['location']} → {item['category']}</div>
"""
        else:
            html += """
                        <div class="location-item error">No locations extracted</div>
"""
        
        html += """
                    </div>
                </div>
            </div>
"""
        
        # Show errors if any
        errors = comparison['errors']
        if errors['missing_locations'] or errors['hallucinated_locations'] or errors['classification_errors']:
            html += """
            <div style="margin-top: 15px; padding: 10px; background-color: #fff3cd; border-radius: 5px;">
                <strong>Errors:</strong>
"""
            if errors['missing_locations']:
                html += f"""
                <p class="error">❌ Missing: {', '.join([e['location'] for e in errors['missing_locations']])}</p>
"""
            if errors['hallucinated_locations']:
                html += f"""
                <p class="error">👻 Hallucinated: {', '.join([e['location'] for e in errors['hallucinated_locations']])}</p>
"""
            if errors['classification_errors']:
                html += f"""
                <p class="warning">⚠️ Misclassified: {', '.join([e['location'] for e in errors['classification_errors']])}</p>
"""
            html += """
            </div>
"""
        
        html += """
        </div>
"""
    
    html += """
    </div>
</body>
</html>
"""
    
    # Write to file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"✅ HTML report generated: {output_path}")
    return output_path


# Example usage function
def generate_report_from_test_results(parser_results, output_filename='parser_comparison_report.html'):
    """
    Generate HTML report from parser test results
    
    Args:
        parser_results: Dictionary returned from visualizer.compare_parsers()
        output_filename: Name of the output HTML file
    """
    return generate_html_report(parser_results, output_filename)