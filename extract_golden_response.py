import json
import sqlite3
import pandas as pd
import time
import traceback
from tqdm import tqdm

def query_database(db_path, query):
    """
    Execute SQL query on database and return success status and DataFrame
    """
    time_limit_ms = 30000

    def progress_handler():
        current_time = time.perf_counter()
        if current_time > (start_time + time_limit_ms / 1000):
            return 1
        return 0

    try:
        conn = sqlite3.connect(db_path)
        conn.set_progress_handler(progress_handler, 100000000)
        start_time = time.perf_counter()
        cursor = conn.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        df = pd.DataFrame(rows, columns=[desc[0] for desc in cursor.description])
        conn.close()
        return True, df
    except Exception as e:
        print(f"Query failed: {e}")
        return False, None

def read_json(file_path):
    """Load JSON file"""
    with open(file_path, 'r') as file:
        return json.load(file)

def extract_golden_responses(dataset_path):
    """
    Extract golden SQL query results with row and column counts

    Args:
        dataset_path: Path to dataset directory containing dev.json and dev_databases/

    Returns:
        List of enriched entries with golden response metadata
    """
    dev_json_path = f"{dataset_path}/dev.json"
    dev_data = read_json(dev_json_path)

    enriched_data = []
    successful_queries = 0
    failed_queries = 0

    print(f"Processing {len(dev_data)} queries...")

    for entry in tqdm(dev_data):
        try:
            # Extract entry information
            question_id = entry['question_id']
            db_id = entry['db_id']
            sql_query = entry['SQL']

            # Build database path
            db_path = f"{dataset_path}/dev_databases/{db_id}/{db_id}.sqlite"

            # Execute query
            success, result_df = query_database(db_path, sql_query)

            # Create enriched entry
            enriched_entry = entry.copy()

            if success and result_df is not None:
                # Extract row and column counts
                num_rows = len(result_df)
                num_cols = len(result_df.columns)

                # Store golden response metadata
                enriched_entry['golden_response'] = {
                    'success': True,
                    'num_rows': num_rows,
                    'num_cols': num_cols
                }
                successful_queries += 1

            else:
                enriched_entry['golden_response'] = {
                    'success': False,
                    'num_rows': -1,
                    'num_cols': -1,
                    'error': 'Query execution failed'
                }
                failed_queries += 1

            enriched_data.append(enriched_entry)

        except Exception as e:
            print(f"Error processing question_id {entry.get('question_id', 'unknown')}: {e}")
            enriched_entry = entry.copy()
            enriched_entry['golden_response'] = {
                'success': False,
                'num_rows': -1,
                'num_cols': -1,
                'error': str(e)
            }
            enriched_data.append(enriched_entry)
            failed_queries += 1

    print(f"Summary: {successful_queries} successful, {failed_queries} failed queries")
    return enriched_data

def main(dataset_path=None):
    if dataset_path is None:
        dataset_path = "/Users/dsaluru/Desktop/BIRD/data/input/dev_mini_first"

    output_path = f"{dataset_path}/dev_with_golden_response.json"

    print(f"Extracting golden responses from: {dataset_path}")

    # Extract golden responses
    enriched_data = extract_golden_responses(dataset_path)

    # Save enriched data
    with open(output_path, 'w') as f:
        json.dump(enriched_data, f, indent=2)

    print(f"Results saved to: {output_path}")

    # Print some statistics
    successful = sum(1 for entry in enriched_data if entry['golden_response']['success'])
    total = len(enriched_data)
    print(f"Success rate: {successful}/{total} ({100*successful/total:.1f}%)")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        main()