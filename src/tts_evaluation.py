import json
import sqlite3
import pandas as pd
import time
from tqdm import tqdm
import traceback

def get_results(data_path, dev_path, predict_path):
    dev = read_json(dev_path)
    predict = read_json(predict_path)
    success_fractions = {}
    gt_issues = 0
    if len(dev) == 1:
        for idx, entry in enumerate(dev):
            try:
                db_id = entry['db_id']
                db_path = f"{data_path}{db_id}/{db_id}.sqlite"
                ground_truth_query = entry['SQL']
                # print("db_path: ", db_path)
                success_gt, ground_truth_result = query_database(db_path.replace("_modified", ""), ground_truth_query)
                if not success_gt:
                    # print("GT Issue: index - ", idx)
                    gt_issues += 1
                prediction_queries = predict[str(idx)]
                total_predictions = len(prediction_queries)
                matches = 0
                if "context length" in "\n".join(prediction_queries).lower(): 
                    continue
                for pred_query in prediction_queries:
                    predicted_query = pred_query.split('\t')[0]
                    success_pred, predicted_result = query_database(db_path, predicted_query)
                    if success_gt and success_pred and not predicted_result.empty and (set(ground_truth_result.apply(tuple, axis=1)) == set(predicted_result.apply(tuple, axis=1))):
                        matches += 1
                if total_predictions > 0:
                    success_fractions[idx] = matches / total_predictions
                else:
                    success_fractions[idx] = 0.0
            except Exception as e:
                print(f"Error: {traceback.format_exc()}", flush=True)
        # print(f"GT issues: {gt_issues}")
        return success_fractions
    else:
        for idx, entry in enumerate(tqdm(dev)):
            try:
                db_id = entry['db_id']
                db_path = f"{data_path}{db_id}/{db_id}.sqlite"
                ground_truth_query = entry['SQL']
                # print("db_path: ", db_path)
                success_gt, ground_truth_result = query_database(db_path.replace("_modified", ""), ground_truth_query)
                if not success_gt:
                    print("GT Issue: index - ", idx)
                    gt_issues += 1
                prediction_queries = predict[str(idx)]
                total_predictions = len(prediction_queries)
                matches = 0
                if "context length" in "\n".join(prediction_queries).lower(): 
                    continue
                for pred_query in prediction_queries:
                    predicted_query = pred_query.split('\t')[0]
                    success_pred, predicted_result = query_database(db_path, predicted_query)
                    if success_pred and not predicted_result.empty and (set(ground_truth_result.apply(tuple, axis=1)) == set(predicted_result.apply(tuple, axis=1))):
                        matches += 1
                if total_predictions > 0:
                    success_fractions[idx] = matches / total_predictions
                else:
                    success_fractions[idx] = 0.0
            except Exception as e:
                print(f"Error: {traceback.format_exc()}", flush=True)
        print(f"GT issues: {gt_issues}")
        return success_fractions

def query_database(db_path, query):
    time_limit_ms = 10000

    def progress_handler():
        current_time = time.perf_counter()
        ptime = (start_time + time_limit_ms / 1000) - current_time
#         print(f"Timer: {ptime}", flush=True)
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
        return False, str(e)

def read_json(file_path):
    with open(file_path, 'r') as file:
        return json.load(file)

def compare_results(db_path, train_path, predict_path):
    train = read_json(train_path)
    predict = read_json(predict_path)

    success_fractions = {}

    for idx, entry in enumerate(tqdm(train)):
        db_id = entry['db_id']
        db_path = f"{db_path}{db_id}/{db_id}.sqlite"
        # print("db_path: ", db_path)
        ground_truth_query = entry['SQL']
        success_gt, ground_truth_result = query_database(db_path.replace("_modified", ""), ground_truth_query)
        
        prediction_queries = predict[str(idx)]
        total_predictions = len(prediction_queries)
        matches = 0

        for pred_query in prediction_queries:
            predicted_query = pred_query.split('\t')[0]
            success_pred, predicted_result = query_database(db_path, predicted_query)
            if success_pred and not predicted_result.empty and set(ground_truth_result.values.flatten()) == set(predicted_result.values.flatten()):
                matches += 1
        
        if total_predictions > 0:
            success_fractions[idx] = matches / total_predictions
        else:
            success_fractions[idx] = 0.0

    return success_fractions
