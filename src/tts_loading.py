from openai import OpenAI, AsyncOpenAI
import json
import random
import re
from tqdm import tqdm
from collections import Counter, defaultdict
import sqlite3
import os
import pandas as pd
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import asyncio
import tiktoken
import multiprocessing
import configparser
import argparse

encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
calls = 0
idx = -999
client = OpenAI(timeout=60.)
aclient = AsyncOpenAI(timeout=60.0)

def extract_entries_idx(indices, sql_source_path, json_source_path, sql_target_path, json_target_path):
    with open(sql_source_path, 'r') as sql_file:
        sql_lines = sql_file.readlines()
    with open(json_source_path, 'r') as json_file:
        json_entries = json.load(json_file)
    max_index = max(indices)
    if max_index >= len(sql_lines) or max_index >= len(json_entries):
        raise ValueError(f"Provided index {max_index} is out of range.")
    selected_sql_lines = [sql_lines[i] for i in indices]
    selected_json_entries = [json_entries[i] for i in indices]
    with open(sql_target_path, 'w') as sql_file:
        for line in selected_sql_lines:
            sql_file.write(line)
    with open(json_target_path, 'w') as json_file:
        json.dump(selected_json_entries, json_file, indent=4)

def load_data_from_json(file_path):
    with open(file_path, 'r') as file:
        return json.load(file)
    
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

def process_directory(directory, db_path, col_path):
    base_directory = os.path.join(db_path, directory)
    database_info = extract_db_info(base_directory)
    augmented_info = augment_db_info(database_info, base_directory, col_path)
    formatted_info = format_db_info(augmented_info)
    formatted_info_no_samples = format_db_info(augmented_info, add_samples=False)
    return formatted_info, formatted_info_no_samples, augmented_info, database_info

def extract_db_info(base_directory):
    directory_name = os.path.basename(os.path.normpath(base_directory))
    sqlite_file = f"{directory_name}.sqlite"
    db_path = os.path.join(base_directory, sqlite_file)
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"No such file: {db_path}")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        db_info = {}
        for table in tables:
            table_name = table[0]
            try:
                cursor.execute(f"PRAGMA table_info(`{table_name}`)")
                columns = cursor.fetchall()
                column_names = [(f"`{col[1]}`", col[2]) for col in columns]  # Quote column names and include type
                table_info = {col[0].strip('`'): {'type': col[1], 'samples': []} for col in column_names}
    
                for col in column_names:
                    try:
                        cursor.execute(f"SELECT {col[0]} FROM `{table_name}` GROUP BY {col[0]} ORDER BY COUNT(*) DESC LIMIT 5")
                        frequent_entries = cursor.fetchall()
                        table_info[col[0].strip('`')]['samples'] = [entry[0] for entry in frequent_entries]
                    except sqlite3.OperationalError as e:
                        pass
                db_info[table_name] = table_info
            except sqlite3.OperationalError as e:
                pass
    finally:
        conn.close()
    return db_info

def format_db_info(db_info, add_samples=True):
    formatted_output = []
    for table_name, columns in db_info.items():
        table_output = f"- Table: {table_name}"
        for column_name, details in columns.items():
            column_type = details['type']
            samples = details['samples']
            metadata = details.get('metadata', '')
            column_output = f"  - Column: {column_name} ({column_type})"
            if len(metadata): column_output += f"\n    - Description: {metadata}"
            if add_samples: column_output += f"\n    - Samples: {samples}"
            table_output += "\n" + column_output 
        formatted_output.append(table_output)
    return "\n".join(formatted_output)

def augment_db_info(db_info, base_directory, col_path):
    description_directory = os.path.join(base_directory, "database_description")
    
    for table_name in db_info.keys():
        description_file = os.path.join(description_directory, f"{table_name}.csv")
        try:
            descriptions = pd.read_csv(description_file)
        except Exception as e: 
            if table_name in db_info:
                for column_name in db_info[table_name].keys():
                    db_info[table_name][column_name]['metadata'] = ""
            continue 
        column_description_exists = 'column_description' in descriptions.columns
        value_description_exists = 'value_description' in descriptions.columns
        for index, row in descriptions.iterrows():
            column_name = row['original_column_name']
            if column_name in db_info[table_name]:
                column_desc = row['column_description'] if column_description_exists and pd.notna(row['column_description']) else ''
                value_desc = row['value_description'] if value_description_exists and pd.notna(row['value_description']) else ''
                metadata = f"{column_desc}, {value_desc}".strip(', ')
                db_info[table_name][column_name]['metadata'] = metadata

    with open(col_path, 'r') as f:
        column_meanings = json.load(f)

    for table_name in db_info.keys():
        description_file = os.path.join(description_directory, f"{table_name}.csv")
        try:
            descriptions = pd.read_csv(description_file)
        except Exception as e:
            continue

        for column_name in db_info[table_name].keys():
            matching_row = descriptions[descriptions['original_column_name'] == column_name]
            column_name_to_use = column_name
            full_column_name = f"{base_directory.split('/')[-1]}|{table_name}|{column_name_to_use}"
            if full_column_name in column_meanings:
                db_info[table_name][column_name]['metadata'] = column_meanings[full_column_name]

    return db_info
