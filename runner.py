from src.tts_loading import *
from src.tts_fs import *
from src.tts_evaluation import *
import asyncio
import time
from datetime import datetime
import glob
from collections import defaultdict
import pandas as pd

def update_query_logs_with_accuracy(run_timestamp, eval_results):
    """Update individual query logs with accuracy results."""
    log_dir = f"logs/run_{run_timestamp}"
    
    for query_index, is_correct in eval_results.items():
        query_log_file = os.path.join(log_dir, f"query_{query_index:03d}.json")
        
        if os.path.exists(query_log_file):
            try:
                with open(query_log_file, 'r') as f:
                    log_data = json.load(f)
                
                # Update accuracy information
                log_data["stages"]["final_result"]["accuracy"] = {
                    "is_correct": is_correct,
                    "ground_truth_executable": True,
                    "evaluation_error": "Accuracy score: 1.0" if is_correct else "Accuracy score: 0.0",
                    "timestamp": datetime.now().isoformat()
                }
                
                with open(query_log_file, 'w') as f:
                    json.dump(log_data, f, indent=2)
                    
            except Exception as e:
                print(f"Failed to update query log {query_index}: {e}")

def generate_single_shot_summary(run_timestamp):
    """Generate summary analysis for single-shot results (simplified version for single-shot)."""
    log_dir = f"logs/run_{run_timestamp}"
    
    # Load query logs
    query_files = glob.glob(os.path.join(log_dir, "query_*.json"))
    query_logs = []
    
    for query_file in sorted(query_files):
        try:
            with open(query_file, 'r') as f:
                query_data = json.load(f)
                query_logs.append(query_data)
        except Exception as e:
            print(f"Error reading {query_file}: {e}")
            continue
    
    # Build matrices for both first generation and final results
    first_gen_matrix = defaultdict(lambda: defaultdict(lambda: {"correct": 0, "total": 0}))
    final_matrix = defaultdict(lambda: defaultdict(lambda: {"correct": 0, "total": 0}))
    
    # Get all unique db_ids and difficulties
    all_db_ids = set()
    all_difficulties = set()
    
    for log in query_logs:
        query_id = log.get("query_index", -1)
        db_id = log.get("db_id", "unknown")
        difficulty = log.get("difficulty", "unknown")
        
        if query_id == -1:
            continue
        
        all_db_ids.add(db_id)
        all_difficulties.add(difficulty)
        
        # Count total for both matrices
        first_gen_matrix[db_id][difficulty]["total"] += 1
        final_matrix[db_id][difficulty]["total"] += 1
        
        # Count correct for first generation
        generation_stage = log.get("stages", {}).get("generation", {})
        initial_accuracy = generation_stage.get("initial_accuracy", {})
        first_gen_is_correct = initial_accuracy.get("is_correct", False)
        
        if first_gen_is_correct:
            first_gen_matrix[db_id][difficulty]["correct"] += 1
        
        # Count correct for final result
        final_result = log.get("stages", {}).get("final_result", {})
        final_accuracy_info = final_result.get("accuracy", {})
        final_is_correct = final_accuracy_info.get("is_correct", False)
        
        if final_is_correct:
            final_matrix[db_id][difficulty]["correct"] += 1
    
    # Convert to DataFrame format
    all_db_ids = sorted(all_db_ids)
    all_difficulties = sorted(all_difficulties)
    
    def create_summary_table(matrix, title):
        """Helper function to create summary table from matrix."""
        # Create the table data
        table_data = []
        
        # Add data rows (one per database)
        for db_id in all_db_ids:
            row = {"Database": db_id}
            db_total_correct = 0
            db_total_count = 0
            
            for difficulty in all_difficulties:
                correct = matrix[db_id][difficulty]["correct"]
                total = matrix[db_id][difficulty]["total"]
                accuracy = correct / total if total > 0 else 0.0
                
                row[difficulty] = f"({correct},{total},{accuracy:.3f})"
                
                db_total_correct += correct
                db_total_count += total
            
            # Add database total
            db_accuracy = db_total_correct / db_total_count if db_total_count > 0 else 0.0
            row["TOTAL"] = f"({db_total_correct},{db_total_count},{db_accuracy:.3f})"
            
            table_data.append(row)
        
        # Add TOTAL row (aggregates across all databases)
        total_row = {"Database": "TOTAL"}
        overall_correct = 0
        overall_total = 0
        
        for difficulty in all_difficulties:
            diff_correct = sum(matrix[db][difficulty]["correct"] for db in all_db_ids)
            diff_total = sum(matrix[db][difficulty]["total"] for db in all_db_ids)
            diff_accuracy = diff_correct / diff_total if diff_total > 0 else 0.0
            
            total_row[difficulty] = f"({diff_correct},{diff_total},{diff_accuracy:.3f})"
            
            overall_correct += diff_correct
            overall_total += diff_total
        
        # Overall accuracy (bottom-right cell)
        overall_accuracy = overall_correct / overall_total if overall_total > 0 else 0.0
        total_row["TOTAL"] = f"({overall_correct},{overall_total},{overall_accuracy:.3f})"
        
        table_data.append(total_row)
        
        # Create DataFrame
        columns = ["Database"] + all_difficulties + ["TOTAL"]
        df = pd.DataFrame(table_data)[columns]
        
        # Print summary table
        print(f"\n{'='*80}")
        print(title)
        print("Format: (correct_count, total_count, accuracy)")
        print(f"{'='*80}")
        print(df.to_string(index=False))
        print(f"{'='*80}")
        
        return df
    
    # Create and display both summary tables
    print("Generating first generation accuracy summary...")
    first_gen_df = create_summary_table(first_gen_matrix, "FIRST GENERATION ACCURACY SUMMARY")
    
    print("Generating final accuracy summary...")
    final_df = create_summary_table(final_matrix, "FINAL GENERATION ACCURACY SUMMARY")
    
    # Save both summaries to CSV
    first_gen_csv_path = os.path.join(log_dir, "first_generation_summary.csv")
    final_csv_path = os.path.join(log_dir, "final_summary.csv")
    
    first_gen_df.to_csv(first_gen_csv_path, index=False)
    final_df.to_csv(final_csv_path, index=False)
    
    print(f"First generation summary saved to: {first_gen_csv_path}")
    print(f"Final summary saved to: {final_csv_path}")

async def main(config_file):
    run_start_time = time.time()
    start_datetime = datetime.now()

    config = configparser.ConfigParser()
    config.read(config_file)

    # Initialize logging timestamp before any processing starts
    run_timestamp = None
    try:
        enable_logging = config.getboolean('LOGGING', 'enable_logging', fallback=False)
        if enable_logging:
            import json
            run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            log_dir = f"logs/run_{run_timestamp}"
            os.makedirs(log_dir, exist_ok=True)
            
            # Save config snapshot
            config_snapshot = {
                "run_id": run_timestamp,
                "timestamp": datetime.now().isoformat(),
                "log_directory": log_dir,
                "config_ini": {section: dict(config.items(section)) for section in config.sections()}
            }
            
            config_file = os.path.join(log_dir, "config_snapshot.json")
            with open(config_file, 'w') as f:
                json.dump(config_snapshot, f, indent=2)
            
            print(f"Logging enabled - logs will be saved to {log_dir}/")
    except Exception as e:
        print(f"Logging setup failed: {e}")

    db_path = config['PATHS']['db_path']
    tables_path = config['PATHS']['tables_path']
    columns_path = config['PATHS']['columns_path']
    queries_path = config['PATHS']['queries_path']
    
    # Set predict_json_path to logs directory or fallback to output directory
    if run_timestamp:
        predict_json_path = f"logs/run_{run_timestamp}/generated.json"
    else:
        predict_json_path = config.get('PATHS', 'predict_json_path', fallback='data/output/generated.json')

    generation_model = config['MODELS']['generation_model']
    backup_generation_model = config['MODELS']['backup_generation_model']
    correction_model = config['MODELS']['correction_model']
    estimation_model = config['MODELS']['estimation_model']

    pool_size = int(config['PARAMETERS']['pool_size'])
    batch_size = int(config['PARAMETERS']['batch_size'])
    query_timeout = config.getint('PARAMETERS', 'query_timeout', fallback=None)

    # Few-shot configuration
    few_shot_n = config.getint('PARAMETERS', 'few_shot_n', fallback=0)
    effort = config.get('PARAMETERS', 'effort', fallback='low')
    train_data_path = "/Users/dsaluru/Desktop/BIRD/data/input/train/train_with_embeddings.json"
    
    # Initialize few-shot manager
    from src.few_shot_examples import FewShotExampleManager
    few_shot_manager = FewShotExampleManager(train_data_path, few_shot_n)

    test = load_data_from_json(queries_path)
    schemas = {}
    for directory in tqdm(os.listdir(db_path)):
        directory_path = os.path.join(db_path, directory)
        if os.path.isdir(directory_path):
            result = process_directory(directory, db_path, columns_path)
            schemas[directory] = result
    print(f"Num queries: {len(test)}", generation_model, correction_model)
    if few_shot_manager.is_enabled():
        print(f"Few-shot learning enabled with {few_shot_n} examples")

    # Pre-open all database connections
    from src.tts_fs import initialize_connections
    unique_db_ids = set(item['db_id'] for item in test)
    initialize_connections(db_path, unique_db_ids)

    results = []
    task_args = [
        (index, item, schemas, generation_model, backup_generation_model, correction_model, estimation_model, db_path, run_timestamp, few_shot_n, effort)
        for index, item in enumerate(test)
    ]
    i = 0
    consecutive_timeouts = 0
    timeout_seconds = 5600

    if query_timeout:
        print(f"Query-level timeout enabled: {query_timeout} seconds per query")

    while i < len(task_args) // batch_size:
        batch_start = len(results)
        try:
            print(f"Processing batch {i+1}/{len(task_args) // batch_size + (1 if len(task_args) % batch_size > 0 else 0)}")
            results = await asyncio.wait_for(
                process_batch(task_args, batch_start, batch_size, process_query, pool_size, results, query_timeout),
                timeout=timeout_seconds
            )
            i += 1
            consecutive_timeouts = 0
        except asyncio.TimeoutError:
            print(f"Batch starting at {batch_start} took too long and was canceled. Retrying...")
            consecutive_timeouts += 1
            if consecutive_timeouts >= 1:
                print(f"Batch starting at {batch_start} failed three times. Terminating...")
                sys.exit(1)

    consecutive_timeouts = 0
    while len(results) < len(task_args):
        batch_start = len(results)
        try:
            remaining_queries = len(task_args) - batch_start
            print(f"Processing final batch with {remaining_queries} remaining queries")
            results = await asyncio.wait_for(
                process_batch(task_args, batch_start, batch_size, process_query, pool_size, results, query_timeout),
                timeout=timeout_seconds
            )
            consecutive_timeouts = 0
        except asyncio.TimeoutError:
            print(f"Batch starting at {batch_start} took too long and was canceled. Retrying...")
            consecutive_timeouts += 1
            if consecutive_timeouts >= 1:
                print(f"Batch starting at {batch_start} failed three times. Terminating...")
                sys.exit(1)

    generated_sqls = {}
    for i in tqdm(range(len(results))):
        sql = results[i][1]
        key = str(i)
        sql = sql 
        sql = re.sub(r'\s+', ' ', sql).strip()
        db_id = test[i]["db_id"]
        generated_sqls[key] = f"{sql}\t----- bird -----\t{db_id}"
    write_data_to_json(generated_sqls, predict_json_path)
    
    # Fix predict format - convert single strings to lists
    print("\nFixing predict.json format...")
    with open(predict_json_path, 'r') as f:
        predict_data = json.load(f)
    
    fixed_predict = {}
    for key, value in predict_data.items():
        # Convert single string to list with one element
        fixed_predict[key] = [value]
    
    # Save the fixed version
    predict_fixed_path = predict_json_path.replace('predict', 'predict_fixed')
    with open(predict_fixed_path, 'w') as f:
        json.dump(fixed_predict, f, indent=2)
    print(f"Fixed format saved to {predict_fixed_path}")
    
    # Run evaluation
    print("\nRunning evaluation...")
    from src.tts_evaluation import get_results
    eval_results = get_results(db_path, queries_path, predict_fixed_path)
    
    # Calculate and print accuracy
    accuracy = sum(eval_results.values()) / len(results)
    print(f"\n{'='*60}")
    print(f"Evaluation Complete!")
    print(f"Total queries: {len(results)}")
    print(f"Correct: {sum(eval_results.values())}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"{'='*60}")
    
    # Update query logs with accuracy results and generate summary if logging enabled
    if run_timestamp:
        try:
            print("Updating query logs with accuracy results...")
            update_query_logs_with_accuracy(run_timestamp, eval_results)
            
            print("Generating summary analysis...")
            generate_single_shot_summary(run_timestamp)
        except Exception as e:
            print(f"Failed to generate summary analysis: {e}")
    
    # Check for any errors in results
    error_count = sum(1 for r in results if len(r) > 1 and isinstance(r[1], Exception))
    if error_count > 0:
        print(f"\nWarning: {error_count} queries had errors during generation")
    
    # Calculate and display total run time
    run_end_time = time.time()
    end_datetime = datetime.now()
    total_duration_seconds = run_end_time - run_start_time
    total_minutes = total_duration_seconds / 60

    # Clean up database connection pool
    print("\nClosing database connections...")
    from src.tts_fs import close_all_connections
    close_all_connections()

    print(f"\n{'='*60}")
    print(f"RUN COMPLETED!")
    print(f"Started:  {start_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Ended:    {end_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Duration: {total_minutes:.2f} minutes ({total_duration_seconds:.1f} seconds)")
    print(f"{'='*60}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('--config', type=str, required=True, help='Path to the config file')
    args = parser.parse_args()
    asyncio.run(main(args.config))
