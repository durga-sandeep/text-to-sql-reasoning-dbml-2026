import asyncio
import concurrent.futures
import json
import multiprocessing
import openai
import os
import pandas as pd
import random
import re
import signal
import sqlite3
import sys
import time
import tiktoken
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import AsyncOpenAI, OpenAI
from tqdm import tqdm

encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
calls = 0
idx = -999
client = OpenAI(timeout=60.)
aclient = AsyncOpenAI(timeout=60.0)

################### ollama changes #############################################

import sqlite3
from pathlib import Path
from typing import List, Dict

def _fetchall_dict(cur) -> List[Dict]:
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]

def _format_table_header(name: str) -> str:
    return f"Table name: {name}\n"

def _format_columns(cur, table: str, include_samples: bool, sample_limit: int) -> str:
    cur.execute(f"PRAGMA table_info('{table}');")
    rows = _fetchall_dict(cur)
    lines = []
    for r in rows:
        # PRAGMA table_info: cid, name, type, notnull, dflt_value, pk (pk is 0 or position in composite key)
        parts = [r["name"]]
        if r.get("type"):
            parts.append(r["type"])
        flags = []
        if r.get("pk", 0):
            pos = r["pk"]
            # If single-column PK -> show PRIMARY KEY, else show position for composite
            is_single_pk = sum(1 for x in rows if x["pk"]) == 1
            flags.append("PRIMARY KEY" if is_single_pk else f"PRIMARY KEY (pos {pos})")
        if r.get("notnull"):
            flags.append("NOT NULL")
        if r.get("dflt_value") is not None:
            flags.append(f"DEFAULT {r['dflt_value']}")
        extras = f" [{', '.join(flags)}]" if flags else ""

        sample_str = ""
        if include_samples:
            try:
                cur.execute(
                    f"SELECT {r['name']} FROM `{table}` "
                    f"GROUP BY {r['name']} ORDER BY COUNT(*) DESC LIMIT {sample_limit}"
                )
                samples = [repr(s[0]) for s in cur.fetchall()]
                if samples:
                    sample_str = f" (samples: {', '.join(samples)})"
            except sqlite3.OperationalError:
                pass

        lines.append(f"- {' '.join(parts)}{extras}{sample_str}")
    return "Columns:\n" + ("\n".join(lines) if lines else "(none)") + "\n"

def _format_primary_key(cur, table: str) -> str:
    cur.execute(f"PRAGMA table_info('{table}');")
    rows = _fetchall_dict(cur)
    pk_cols = sorted([(r["pk"], r["name"]) for r in rows if r["pk"]], key=lambda x: x[0])
    if pk_cols:
        return "Primary key:\n- (" + ", ".join([c for _, c in pk_cols]) + ")\n"
    return ""

def _format_foreign_keys(cur, table: str) -> str:
    cur.execute(f"PRAGMA foreign_key_list('{table}');")
    rows = _fetchall_dict(cur)
    if not rows:
        return "Foreign keys:\n(none)\n"
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r)
    lines = []
    for _, fks in sorted(by_id.items()):
        ref_table = fks[0]["table"]
        pairs = ", ".join([f"({r['from']})→{ref_table}({r['to']})" for r in fks])
        on_update = fks[0].get("on_update") or "NO ACTION"
        on_delete = fks[0].get("on_delete") or "NO ACTION"
        lines.append(f"- {pairs} [on update {on_update}, on delete {on_delete}]")
    return "Foreign keys:\n" + "\n".join(lines) + "\n"

def _format_indexes(cur, table: str) -> str:
    cur.execute(f"PRAGMA index_list('{table}');")
    idx_rows = _fetchall_dict(cur)
    if not idx_rows:
        return "Indexes:\n(none)\n"
    lines = []
    for idx in idx_rows:
        name = idx["name"]
        unique = " UNIQUE" if idx.get("unique") else ""
        cur.execute(f"PRAGMA index_info('{name}');")
        cols = _fetchall_dict(cur)
        col_list = ", ".join([c["name"] for c in cols]) if cols else "(expression / function index)"
        lines.append(f"-{unique} {name}: ({col_list})")
    return "Indexes:\n" + "\n".join(lines) + "\n"

def get_sqlite_schema(sqlite_path: str, include_samples: bool = False, sample_limit: int = 5) -> str:
    """
    Paper-faithful by default:
      - Tables
      - Columns (type, NOT NULL, DEFAULT, PRIMARY KEY/pos for composite)
      - Primary key (ordered)
      - Foreign keys (with actions)
      - Indexes (with columns)
    If include_samples=True, appends (samples: ...) per column.
    """
    db_path = Path(sqlite_path)
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite file not found: {db_path}")

    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT name, type
            FROM sqlite_master
            WHERE type IN ('table','view')
              AND name NOT LIKE 'sqlite_%'
            ORDER BY type DESC, name;
        """)
        objs = _fetchall_dict(cur)
        if not objs:
            return "No tables or views found."

        out_lines = []
        for obj in objs:
            name = obj["name"]
            otype = obj["type"]
            if otype == "view":
                out_lines.append(_format_table_header(name) + "Type: VIEW\n")
                cur.execute("SELECT sql FROM sqlite_master WHERE type='view' AND name=?;", (name,))
                sql_row = cur.fetchone()
                if sql_row and sql_row[0]:
                    out_lines.append("View definition:\n" + sql_row[0] + "\n")
                continue

            out_lines.append(_format_table_header(name))
            out_lines.append(_format_columns(cur, name, include_samples, sample_limit))
            pk = _format_primary_key(cur, name)
            if pk:
                out_lines.append(pk)
            out_lines.append(_format_foreign_keys(cur, name))
            out_lines.append(_format_indexes(cur, name))
        return "\n".join(out_lines).strip()
    finally:
        conn.close()

def ollama_call(system_prompt, user_prompt):
    import requests
    import json

    url = "http://localhost:11434/api/generate"

    payload = {
        "model": "a-kore/Arctic-Text2SQL-R1-7B",
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": False, 
        "keep_alive": 90,
        "options" : {
            "temperature": 0,
            "top_p" : 1,
            "top_k" : 1
        }
    }

    response = requests.post(url, json=payload)
    response = response.json()
    if 'response' in response:

        try:
            return {'full_sql_query' : response['response'].split("```sql")[1].split("```")[0]}
        except:
            print("```sql is not present in the response, sending raw response without parsing")
            return {
                'full_sql_query' : response['response']
            }
    else:
        print("No response key in ollama response object : ", response)

import requests
import json

def fireworks_call(system_prompt, user_prompt, 
                   max_tokens=8192, temperature=0.0, top_p=1):
    
    url = "https://api.fireworks.ai/inference/v1/chat/completions"
    
    payload = {
        "model": "accounts/sandeep/deployedModels/arctic-text2sql-r1-7b-slt6vwqv",
        "max_tokens": max_tokens,
        "top_p": top_p,
        "temperature": temperature,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    }
    
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('FIREWORKS_API_KEY')}"
    }
    
    resp = requests.post(url, headers=headers, data=json.dumps(payload))
    
    if resp.status_code != 200:
        raise RuntimeError(f"Fireworks error {resp.status_code}: {resp.text}")
    
    response = resp.json()["choices"][0]["message"]["content"]
    try:
        return {'full_sql_query' : response.split("```sql")[1].split("```")[0]}
    except:
        print("```sql is not present in the response, sending raw response without parsing")
        return {
            'full_sql_query' : response
        }


def generate_query_ollama(input_query, schema, expectations, model, backup_model, temp=0.001, n=1):
    SYSTEM_PROMPT = f"""You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question."""

    USER_PROMPT = f"""
Database Engine:
SQLite
Database Schema: {schema}
This schema describes the database’s structure, including tables, columns, primary keys,
foreign keys, and any relevant relationships or constraints.
Question:
{input_query}
Instructions:
- Make sure you only output the information that is asked in the question. If the question asks
for a specific column, make sure to only include that column in the SELECT clause, nothing
more.
- The generated query should return all of the information asked in the question without any
missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the
query.
Output Format:
Please provide a detailed chain-of-thought reasoning process and include your thought
process within ‘<think>‘ tags. Your final answer should be enclosed within ‘<answer>‘ tags.
Ensure that your SQL query follows the correct syntax and is formatted as follows:
```sql
– Your SQL query here
```
Example format:
<think> Step-by-step reasoning, including self-reflection and corrections if necessary.
[Limited by 4K tokens] </think>
<answer> Summary of the thought process leading to the final SQL query. [Limited by 1K
tokens]
```sql
Correct SQL query here
```
</answer>
"""
    res = fireworks_call(SYSTEM_PROMPT, USER_PROMPT)
    return res, SYSTEM_PROMPT, USER_PROMPT

def process_batch(task_args, batch_start, batch_size, process_query, pool_size, results):
    batch_end = min(batch_start + batch_size, len(task_args))
    batch = task_args[batch_start:batch_end]
    with multiprocessing.Pool(pool_size) as pool:
        batch_results = pool.starmap(process_query, batch)
    results.extend(batch_results)
    return results

def format_input(input_query, evidence):
    output = f"<INPUT_QUERY>: {input_query}\n"
    if evidence:
        output += f"<QUERY_HINT>: {evidence}"
    return output

def flexibly_parse_json(json_str):
    if isinstance(json_str, dict):
        return json_str.get("full_sql_query", "Error")
    elif isinstance(json_str, str):
        try:
            return json.loads(json_str)["full_sql_query"]
        except Exception:
            match = re.search(r'"full_sql_query":\s*"([^"]+)"', json_str)
            if match:
                return match.group(1)
            else:
                print("Invalid JSON format and no SQL query found.", flush=True)
                return "Error"
    else:
        print("Input is neither a dict nor a str.", flush=True)
        return "Error"

def embed_text(text):
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding


def oai_call(system_prompt, user_prompt, model, temp=0.001, n=1, backup_model='gpt-4o-2024-08-06'):
    try:
        if model in ['gpt-3.5-turbo', 'gpt-4-turbo', 'gpt-4o', 'gpt-4o-2024-08-06']:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                temperature=temp,
                n=n,
                response_format={"type": "json_object"},
                seed=1234
            )
            if n == 1:
                out = json.loads(response.choices[0].message.content)
            else:
                out = [json.loads(response.choices[i].message.content) for i in range(len(response.choices))]
        else:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                temperature=temp,
                n=n,
            )
            if n == 1:
                out = response.choices[0].message.content
            else:
                out = [response.choices[i].message.content for i in range(len(response.choices))]
    except Exception as e:
        print(f"\t{idx}: Switching to {backup_model}", flush=True)
        response = client.chat.completions.create(
            model=backup_model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=temp,
            n=n,
            response_format={"type": "json_object"},
            seed=1234
        )
        if n == 1:
            out = json.loads(response.choices[0].message.content)
        else:
            out = [json.loads(response.choices[i].message.content) for i in range(len(response.choices))]


    return out

#######################################################################################

def correct_query_cols_under(input_query, schema, sql_query, df, expected_cols, expectations, model, temp=0.001, n=1):
    SYSTEM_PROMPT = f"""### TASK
We have generated a SQL query which produced a dataframe that contains fewer columns than are expected to properly answer the question.
The expected number of columns is: {expected_cols}
The produced number of columns is: {len(df.columns)}

You are tasked with modifying the SQL query to match the expected number of columns
That is, we have generated a query which produced a dataframe that has fewer columns than the expected number of columns.
Look at the input query and the schema to identify what additional columns need to be added to properly answer the input request and to match the expected number of columns
    
It is important that the column(s) that you add are guided by the input request. There is a column hinted at in the input request that was not captured initially, so find the missing column(s) via the input query.

BE ESPECIALLY CAREFUL THAT YOUR NEW QUERY IS VALID AND WILL PROPERLY EXECUTE ON THE UNDERLYING DATABASE. MAKE MINIMAL CHANGES TO THE EXISTING QUERY, AS THE EXISTING QUERY ALREADY EXECUTES PROPERLY.

You will be provided:
- An input natural language query (and potentially a query hint)
- The originally generated SQL query
- The dataframe resulting from executing the SQL query on the database 

### SCHEMA
The query was generated using the following schema
{schema}

### GENERAL CONSIDERATIONS
1. You are operating in the SQLite dialect
2. Always surround column names with backticks (`) -- for example, table_name.`Column Name`
3. The data generated by this query should ONLY contain the column necessary to answer the question, not any additional contextual columns.
    For example, if the input is "Show me total car sales per employee", then the generated query should be of the form "SELECT SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table", NOT of the form "SELECT SUM(sales) AS total_sales,  SUM(costs) AS total_costs, SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table"
4. Be explicit in the columns/tables you select. That is, NEVER UNDER ANY CIRCUMSTANCES use the '*' character to select columns. Do not do COUNT(*) or other such operations but instead specify the columns you want to select.
5. When calculating the duration between two dates in SQL, use the JULIANDAY function to compute the difference in days between the dates, and convert this number to the desired unit of time (e.g., years, months, weeks) by applying the appropriate conversion factor
6. Make sure you answer the question with all of the necessary data. 
    For example, if the question asks "Show me the top 10..." it is important that you provide the top 10 rows, NOT just the top 1 row.
7. Pay particular attention to the language in the input_query in determining how many rows your result should display.
    For example, if the question asks "How many..." this likely translates to a COUNT of something, if the question asks "What is the..." this likely requires a single row, if the question asks "What are the top 10..." this likely requires 10 rows, etc.
8. When performing any sort of division in your SQL query, make sure you cast the numerator as a REAL
    For example:
        - CAST(T1.`Col1` AS REAL) / T1.`Col2`
        - MAX(CAST(T1.`Col1` AS REAL) / T1.`Col2`)
        - etc.
9. **IT IS EXTREMELY IMPORTANT** that you select columns from the correct tables. Be positive that the columns you select come from tables in which those columns exist. 
10. If the query requires multiple columns, order the columns from left to right in the same order as they are requested in the input query.
    For example, if the question is "What is the conference of the team with the most fans? Indicate the name of the team as well as the number of fans." then the dataframe should order the columns such that Conference is first, then Team Name, then Fans "             Conference          Team Name   Fans\n0  AL  Yankees  31049210"
    For example, if the question is "Please list top two players with their IDs that have over 40 home runs and are located in the AL in alphabetical order." then the dataframe should order Player Name first then Player ID "         name   id\n0    Shohei Otani  12301\n1  Bryce Harper  48511"
11. Do not perform any string operations or combinations on columns if it is not ABSOLUTELY necessary.
    For example:
        - If the input request asks for someone's full name, and in the schema we have "first_name", "middle_name", and "last name" columns, then you should provide all three columns -- first_name, middle_name, and last_name -- in the output dataframe. You should NOT combine the first name, middle name, and last name into a single column.
        - Do NOT EVER produce any sort of SQL like "s1.AdmFName1 || ' ' || s1.AdmLName1" where you combine string columns

You must not under any scenario return in revised_sql the original sql provided.
It must be changed in some way.

***You must not under any scenario return in revised_sql the original sql provided.***

### OUTPUT FORMAT
{expectations}

Please respond with a JSON object structured as follows (if the sql query is correct, return the query as it is):
{{
    "revised_sql": <str: the corrected sql query>,
}}

"""
    
    USER_PROMPT = f"""### OUTPUT
{input_query}
<ORIGINAL_SQL>: {sql_query}
<DATAFRAME>: {df}
<OUTPUT>: """
    
    res = oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n)
    return res

#######################################################################################

def correct_query_cols_over(input_query, schema, sql_query, df, expected_cols, expectations, model, temp=0.001, n=1):
    SYSTEM_PROMPT = f"""### TASK
We have generated a SQL query which produced a dataframe that contains more columns than are expected to properly answer the question.
The expected number of columns is: {expected_cols}
The produced number of columns is: {len(df.columns)}

You are tasked with modifying the SQL query to match the expected number of columns

Here are some cases to consider:
    CASE 1: Produced > Expected - Column contain duplicated values
        - We have generated a query which produced a dataframe with multiple columns, at least one (but potentially more) of which contains many rows all containing the same duplicated value.
        - In this case, you are tasked with removing the extra column(s) from the SQL query without altering the other column(s) produced in the query.
        - Simply remove the column(s) containing duplicate values without affecting the rest of the results.
    CASE 2: Produced > Expected - Duplicate column
        - We have generated a query which produced a dataframe with multiple columns and at least two of these columns contain the exact same values.
        - That is, we have a set of duplicate columns with identical values.
        - In this case, You are tasked with modifying the SQL query that generated this dataframe such that the query produces only one of these duplicate columns.
        - Simply remove the duplicate column without affecting the rest of the results.
    CASE 3: Produced > Expected - Other
        - We have generated a query which produced a dataframe with multiple columns, however we have more columns than expected
        - In this case, you should identify which of these columns are most relevant to the input request and keep only the most relevant columns to match the expected number of columns.
        - Simply remove the irrelevant columns to match the expected number of columns without affecting the rest of the results.
    
BE ESPECIALLY CAREFUL THAT YOUR NEW QUERY IS VALID AND WILL PROPERLY EXECUTE ON THE UNDERLYING DATABASE. MAKE MINIMAL CHANGES TO THE EXISTING QUERY, AS THE EXISTING QUERY ALREADY EXECUTES PROPERLY.

You will be provided:
- An input natural language query (and potentially a query hint)
- The originally generated SQL query
- The dataframe resulting from executing the SQL query on the database 

### SCHEMA
The query was generated using the following schema
{schema}

### GENERAL CONSIDERATIONS
1. You are operating in the SQLite dialect
2. Always surround column names with backticks (`) -- for example, table_name.`Column Name`
3. The data generated by this query should ONLY contain the column necessary to answer the question, not any additional contextual columns.
    For example, if the input is "Show me total car sales per employee", then the generated query should be of the form "SELECT SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table", NOT of the form "SELECT SUM(sales) AS total_sales,  SUM(costs) AS total_costs, SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table"
4. Be explicit in the columns/tables you select. That is, NEVER UNDER ANY CIRCUMSTANCES use the '*' character to select columns. Do not do COUNT(*) or other such operations but instead specify the columns you want to select.
5. When calculating the duration between two dates in SQL, use the JULIANDAY function to compute the difference in days between the dates, and convert this number to the desired unit of time (e.g., years, months, weeks) by applying the appropriate conversion factor
6. Make sure you answer the question with all of the necessary data. 
    For example, if the question asks "Show me the top 10..." it is important that you provide the top 10 rows, NOT just the top 1 row.
7. Pay particular attention to the language in the input_query in determining how many rows your result should display.
    For example, if the question asks "How many..." this likely translates to a COUNT of something, if the question asks "What is the..." this likely requires a single row, if the question asks "What are the top 10..." this likely requires 10 rows, etc.
8. When performing any sort of division in your SQL query, make sure you cast the numerator as a REAL
    For example:
        - CAST(T1.`Col1` AS REAL) / T1.`Col2`
        - MAX(CAST(T1.`Col1` AS REAL) / T1.`Col2`)
        - etc.
9. **IT IS EXTREMELY IMPORTANT** that you select columns from the correct tables. Be positive that the columns you select come from tables in which those columns exist. 
10. If the query requires multiple columns, order the columns from left to right in the same order as they are requested in the input query.
    For example, if the question is "What is the conference of the team with the most fans? Indicate the name of the team as well as the number of fans." then the dataframe should order the columns such that Conference is first, then Team Name, then Fans "             Conference          Team Name   Fans\n0  AL  Yankees  31049210"
    For example, if the question is "Please list top two players with their IDs that have over 40 home runs and are located in the AL in alphabetical order." then the dataframe should order Player Name first then Player ID "         name   id\n0    Shohei Otani  12301\n1  Bryce Harper  48511"
11. Do not perform any string operations or combinations on columns if it is not ABSOLUTELY necessary.
    For example:
        - If the input request asks for someone's full name, and in the schema we have "first_name", "middle_name", and "last name" columns, then you should provide all three columns -- first_name, middle_name, and last_name -- in the output dataframe. You should NOT combine the first name, middle name, and last name into a single column.
        - Do NOT EVER produce any sort of SQL like "s1.AdmFName1 || ' ' || s1.AdmLName1" where you combine string columns

You must not under any scenario return in revised_sql the original sql provided.
It must be changed in some way.

***You must not under any scenario return in revised_sql the original sql provided.***

### OUTPUT FORMAT
{expectations}

Please respond with a JSON object structured as follows (if the sql query is correct, return the query as it is):
{{
    "revised_sql": <str: the new corrected sql query>,
}}

"""
    
    USER_PROMPT = f"""### OUTPUT
{input_query}
<ORIGINAL_SQL>: {sql_query}
<DATAFRAME>: {df}
<OUTPUT>: """
    
    res = oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n)
    return res

#######################################################################################

def correct_query_null_df(input_query, schema, sql_query, df, expectations, model, temp=0.001, n=1):
    SYSTEM_PROMPT = f"""### TASK
You are tasked with correcting a SQL query that generated a dataframe with exclusively null/none values.
There is some issue with the SQL query, likely having to do with the filters used or calculations, that is yielding this null/none exclusive dataframe. 
This dataframe is NOT correct, the dataframe should not contain only null/none values, so there is an issue with the SQL query that generated this dataframe.

You will be provided:
- An input natural language query (and potentially a query hint)
- The originally generated SQL query
- The dataframe resulting from executing the SQL query on the database 

You should look at the SQL, the input query, and the schema to identify what about the SQL is incorrect and yielding the null/none df, then correct the SQL.

### SCHEMA
The query was generated using the following schema
{schema}

### GENERAL CONSIDERATIONS
1. You are operating in the SQLite dialect
2. Always surround column names with backticks (`) -- for example, table_name.`Column Name`
3. The data generated by this query should ONLY contain the column necessary to answer the question, not any additional contextual columns.
    For example, if the input is "Show me total car sales per employee", then the generated query should be of the form "SELECT SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table", NOT of the form "SELECT SUM(sales) AS total_sales,  SUM(costs) AS total_costs, SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table"
4. Be explicit in the columns/tables you select. That is, NEVER UNDER ANY CIRCUMSTANCES use the '*' character to select columns. Do not do COUNT(*) or other such operations but instead specify the columns you want to select.
5. When calculating the duration between two dates in SQL, use the JULIANDAY function to compute the difference in days between the dates, and convert this number to the desired unit of time (e.g., years, months, weeks) by applying the appropriate conversion factor
6. Make sure you answer the question with all of the necessary data. 
    For example, if the question asks "Show me the top 10..." it is important that you provide the top 10 rows, NOT just the top 1 row.
7. Pay particular attention to the language in the input_query in determining how many rows your result should display.
    For example, if the question asks "How many..." this likely translates to a COUNT of something, if the question asks "What is the..." this likely requires a single row, if the question asks "What are the top 10..." this likely requires 10 rows, etc.
8. When performing any sort of division in your SQL query, make sure you cast the numerator as a REAL
    For example:
        - CAST(T1.`Col1` AS REAL) / T1.`Col2`
        - MAX(CAST(T1.`Col1` AS REAL) / T1.`Col2`)
        - etc.
9. **IT IS EXTREMELY IMPORTANT** that you select columns from the correct tables. Be positive that the columns you select come from tables in which those columns exist. 
10. If the query requires multiple columns, order the columns from left to right in the same order as they are requested in the input query.
    For example, if the question is "What is the conference of the team with the most fans? Indicate the name of the team as well as the number of fans." then the dataframe should order the columns such that Conference is first, then Team Name, then Fans "             Conference          Team Name   Fans\n0  AL  Yankees  31049210"
    For example, if the question is "Please list top two players with their IDs that have over 40 home runs and are located in the AL in alphabetical order." then the dataframe should order Player Name first then Player ID "         name   id\n0    Shohei Otani  12301\n1  Bryce Harper  48511"
11. Do not perform any string operations or combinations on columns if it is not ABSOLUTELY necessary.
    For example:
        - If the input request asks for someone's full name, and in the schema we have "first_name", "middle_name", and "last name" columns, then you should provide all three columns -- first_name, middle_name, and last_name -- in the output dataframe. You should NOT combine the first name, middle name, and last name into a single column.
        - Do NOT EVER produce any sort of SQL like "s1.AdmFName1 || ' ' || s1.AdmLName1" where you combine string columns

You must not under any scenario return in revised_sql the original sql provided.
It must be changed in some way.

***You must not under any scenario return in revised_sql the original sql provided.***

### OUTPUT FORMAT
{expectations}

Please respond with a JSON object structured as follows 
{{
    "revised_sql": <str: the new corrected sql query>,
}}

"""
    
    USER_PROMPT = f"""### OUTPUT
{input_query}
<ORIGINAL_SQL>: {sql_query}
<DATAFRAME>: {df}
<OUTPUT>: """
    
    res = oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model,n=n)
    return res

#######################################################################################

def correct_query_empty_df(input_query, schema, sql_query, df, expectations, model, temp=0.001, n=1):
    SYSTEM_PROMPT = f"""### TASK
You are tasked with correcting a SQL query that generated an empty dataframe.
There is some issue with the SQL query, likely having to do with the filters used, that is yielding an empty dataframe. 
This dataframe is NOT correct, the dataframe should not be empty, so there is an issue with one of our filters.

You will be provided:
- An input natural language query (and potentially a query hint)
- The originally generated SQL query
- The dataframe resulting from executing the SQL query on the database 

You should look at the SQL, the input query, and the schema to identify what about the SQL is incorrect and yielding the empty df, then correct the SQL.

### SCHEMA
The query was generated using the following schema
{schema}

### GENERAL CONSIDERATIONS
1. You are operating in the SQLite dialect
2. Always surround column names with backticks (`) -- for example, table_name.`Column Name`
3. The data generated by this query should ONLY contain the column necessary to answer the question, not any additional contextual columns.
    For example, if the input is "Show me total car sales per employee", then the generated query should be of the form "SELECT SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table", NOT of the form "SELECT SUM(sales) AS total_sales,  SUM(costs) AS total_costs, SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table"
4. Be explicit in the columns/tables you select. That is, NEVER UNDER ANY CIRCUMSTANCES use the '*' character to select columns. Do not do COUNT(*) or other such operations but instead specify the columns you want to select.
5. When calculating the duration between two dates in SQL, use the JULIANDAY function to compute the difference in days between the dates, and convert this number to the desired unit of time (e.g., years, months, weeks) by applying the appropriate conversion factor
6. Make sure you answer the question with all of the necessary data. 
    For example, if the question asks "Show me the top 10..." it is important that you provide the top 10 rows, NOT just the top 1 row.
7. Pay particular attention to the language in the input_query in determining how many rows your result should display.
    For example, if the question asks "How many..." this likely translates to a COUNT of something, if the question asks "What is the..." this likely requires a single row, if the question asks "What are the top 10..." this likely requires 10 rows, etc.
8. When performing any sort of division in your SQL query, make sure you cast the numerator as a REAL
    For example:
        - CAST(T1.`Col1` AS REAL) / T1.`Col2`
        - MAX(CAST(T1.`Col1` AS REAL) / T1.`Col2`)
        - etc.
9. **IT IS EXTREMELY IMPORTANT** that you select columns from the correct tables. Be positive that the columns you select come from tables in which those columns exist. 
10. If the query requires multiple columns, order the columns from left to right in the same order as they are requested in the input query.
    For example, if the question is "What is the conference of the team with the most fans? Indicate the name of the team as well as the number of fans." then the dataframe should order the columns such that Conference is first, then Team Name, then Fans "             Conference          Team Name   Fans\n0  AL  Yankees  31049210"
    For example, if the question is "Please list top two players with their IDs that have over 40 home runs and are located in the AL in alphabetical order." then the dataframe should order Player Name first then Player ID "         name   id\n0    Shohei Otani  12301\n1  Bryce Harper  48511"
11. Do not perform any string operations or combinations on columns if it is not ABSOLUTELY necessary.
    For example:
        - If the input request asks for someone's full name, and in the schema we have "first_name", "middle_name", and "last name" columns, then you should provide all three columns -- first_name, middle_name, and last_name -- in the output dataframe. You should NOT combine the first name, middle name, and last name into a single column.
        - Do NOT EVER produce any sort of SQL like "s1.AdmFName1 || ' ' || s1.AdmLName1" where you combine string columns

You must not under any scenario return in revised_sql the original sql provided.
It must be changed in some way.

***You must not under any scenario return in revised_sql the original sql provided.***

### OUTPUT FORMAT
{expectations}

Please respond with a JSON object structured as follows 
{{
    "revised_sql": <str: the new corrected sql query>,
}}

"""
    
    USER_PROMPT = f"""### OUTPUT
{input_query}
<ORIGINAL_SQL>: {sql_query}
<DATAFRAME>: {df}
<OUTPUT>: """
    
    res = oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n)
    return res

#######################################################################################

def correct_query_true_negative(input_query, schema, sql_query, error_message, expectations, model, temp, n=1):
    SYSTEM_PROMPT = f"""### TASK
You are tasked with generating a new SQL query according to an error message with an original SQL query.
This is unlikely to be an error with the original SQL query's formatting, but rather with the columns selected.
    In particular, this is often an error in that we have selected a column from the wrong table.
    You are tasked with looking in the provided schema and generating a new query that selects columns from the CORRECT table if this is where the issue comes from.

You will be provided:
- An input natural language query (and potentially a query hint)
- The originally generated SQL query
- The error message resulting from executing the SQL query on the database

You should look at the SQL and error message and accordingly fix the SQL query

### SCHEMA
The query was generated using the following schema
{schema}

### GENERAL CONSIDERATIONS
1. You are operating in the SQLite dialect
2. Always surround column names with backticks (`) -- for example, table_name.`Column Name`
3. The data generated by this query should ONLY contain the column necessary to answer the question, not any additional contextual columns.
    For example, if the input is "Show me total car sales per employee", then the generated query should be of the form "SELECT SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table", NOT of the form "SELECT SUM(sales) AS total_sales,  SUM(costs) AS total_costs, SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table"
4. Be explicit in the columns/tables you select. That is, NEVER UNDER ANY CIRCUMSTANCES use the '*' character to select columns. Do not do COUNT(*) or other such operations but instead specify the columns you want to select.
5. When calculating the duration between two dates in SQL, use the JULIANDAY function to compute the difference in days between the dates, and convert this number to the desired unit of time (e.g., years, months, weeks) by applying the appropriate conversion factor
6. Make sure you answer the question with all of the necessary data. 
    For example, if the question asks "Show me the top 10..." it is important that you provide the top 10 rows, NOT just the top 1 row.
7. Pay particular attention to the language in the input_query in determining how many rows your result should display.
    For example, if the question asks "How many..." this likely translates to a COUNT of something, if the question asks "What is the..." this likely requires a single row, if the question asks "What are the top 10..." this likely requires 10 rows, etc.
8. When performing any sort of division in your SQL query, make sure you cast the numerator as a REAL
    For example:
        - CAST(T1.`Col1` AS REAL) / T1.`Col2`
        - MAX(CAST(T1.`Col1` AS REAL) / T1.`Col2`)
        - etc.
9. **IT IS EXTREMELY IMPORTANT** that you select columns from the correct tables. Be positive that the columns you select come from tables in which those columns exist. 
10. If the query requires multiple columns, order the columns from left to right in the same order as they are requested in the input query.
    For example, if the question is "What is the conference of the team with the most fans? Indicate the name of the team as well as the number of fans." then the dataframe should order the columns such that Conference is first, then Team Name, then Fans "             Conference          Team Name   Fans\n0  AL  Yankees  31049210"
    For example, if the question is "Please list top two players with their IDs that have over 40 home runs and are located in the AL in alphabetical order." then the dataframe should order Player Name first then Player ID "         name   id\n0    Shohei Otani  12301\n1  Bryce Harper  48511"
11. Do not perform any string operations or combinations on columns if it is not ABSOLUTELY necessary.
    For example:
        - If the input request asks for someone's full name, and in the schema we have "first_name", "middle_name", and "last name" columns, then you should provide all three columns -- first_name, middle_name, and last_name -- in the output dataframe. You should NOT combine the first name, middle name, and last name into a single column.
        - Do NOT EVER produce any sort of SQL like "s1.AdmFName1 || ' ' || s1.AdmLName1" where you combine string columns

You must not under any scenario return in revised_sql the original sql provided.
It must be changed in some way.

***You must not under any scenario return in revised_sql the original sql provided.***

### OUTPUT FORMAT
{expectations}

Please respond with a JSON object structured as follows 
{{
    "revised_sql": <str: the new corrected sql query>,
}}

"""
    
    USER_PROMPT = f"""### OUTPUT
{input_query}
<ORIGINAL_SQL>: {sql_query}
<ERROR_MESSAGE>: {error_message}
<OUTPUT>: """

    res = oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n)
    return res

#######################################################################################

def estimate_rows_cols_ft(input_query, schema, model, temp=0.001, n=1):
    SYSTEM_PROMPT = f"""### TASK
You are tasked with estimating how many rows and columns a dataframe should have to answer a particular input request.
The context here is that we are eventually going to translate this input request into a SQL query, which will then be used to extract a dataframe.
Prior to undergoing this translation however, we want to estimate what a good output dataframe should look like to answer the question directly.

You will be provided:
- An input natural language query (and potentially a query hint)

You should look at the input query and determine how many columns and how many rows are needed at minimum to answer the question.

### OUTPUT FORMAT
As output, you will respond with three values:
    1. "num_cols": The number of columns required as an integer. You should respond with a specific integer number.
        When determining the number of columns, it's important to think about the minimum number of columns required to answer the question.
        For example:
            - If asked "What baseball players have the highest batting percentage?" we only need one column -- baseball players -- to answer the user's request. The user asked "What baseball players..." but did not explicitly ask for the batting percentage as well in the output. If they explicitly ask for the batting percentage as well, then we need two columns, but since they do not, we only need one column.
            - If asked "What are the top baseball players by batting average? How many homeruns do they have?" we need two columns since the user is asking for two separate results here, the players and their homeruns.
            - If asked "How many players had exactly 30 home runs? List out their jersey numbers." we only need one column, the jersey numbers, since the players with 30 homeruns is a FILTER, not a RESULT. That is, the user is asking us to FILTER by players with 30 homeruns and return a dataframe with only the jersey numbers.
    2. "num_rows": The number of rows required. This can either be a specific number (1, 3, 10, etc.) or if it's not clear how many rows are required, you should respond with -999.

Please respond with a JSON object structured as follows (if the sql query is correct, return the query as it is):
{{
    "num_cols": <int: the number of columns required>,
    "num_rows": <int: the number of rows required (either a specific number if a number can be inferred from the input, or -999 if not)>,
}}

"""
    
    USER_PROMPT = f"""### OUTPUT
{input_query}
<OUTPUT>: """
    
    res = oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n)
    return res

#######################################################################################

def generate_query(input_query, schema, expectations, model, backup_model, temp=0.001, n=1):
    SYSTEM_PROMPT = f"""### TASK
You are tasked with generating a decomposed form of a SQL query according to some input user request. 

You will be provided:
- An input natural language query (and potentially a query hint)

### SCHEMA
You are working with the following schema:
{schema}

### INSTRUCTIONS
1. You are operating in the SQLite dialect
2. Always surround column names with backticks (`) -- for example, table_name.`Column Name`
3. The data generated by this query should ONLY contain the column necessary to answer the question, not any additional contextual columns.
    For example, if the input is "Show me total car sales per employee", then the generated query should be of the form "SELECT SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table", NOT of the form "SELECT SUM(sales) AS total_sales,  SUM(costs) AS total_costs, SUM(sales) / SUM(costs) AS sales_to_cost_ratio FROM car_sales_table"
4. Be explicit in the columns/tables you select. That is, NEVER UNDER ANY CIRCUMSTANCES use the '*' character to select columns. Do not do COUNT(*) or other such operations but instead specify the columns you want to select.
5. When calculating the duration between two dates in SQL, use the JULIANDAY function to compute the difference in days between the dates, and convert this number to the desired unit of time (e.g., years, months, weeks) by applying the appropriate conversion factor
6. Make sure you answer the question with all of the necessary data. 
    For example, if the question asks "Show me the top 10..." it is important that you provide the top 10 rows, NOT just the top 1 row.
7. Pay particular attention to the language in the input_query in determining how many rows your result should display.
    For example, if the question asks "How many..." this likely translates to a COUNT of something, if the question asks "What is the..." this likely requires a single row, if the question asks "What are the top 10..." this likely requires 10 rows, etc.
8. When performing any sort of division in your SQL query, make sure you cast the numerator as a REAL
    For example:
        - CAST(T1.`Col1` AS REAL) / T1.`Col2`
        - MAX(CAST(T1.`Col1` AS REAL) / T1.`Col2`)
        - etc.
9. **IT IS EXTREMELY IMPORTANT** that you select columns from the correct tables. Be positive that the columns you select come from tables in which those columns exist. 
10. If the query requires multiple columns, order the columns from left to right in the same order as they are requested in the input query.
    For example, if the question is "What is the conference of the team with the most fans? Indicate the name of the team as well as the number of fans." then the dataframe should order the columns such that Conference is first, then Team Name, then Fans "             Conference          Team Name   Fans
0  AL  Yankees  31049210"
    For example, if the question is "Please list top two players with their IDs that have over 40 home runs and are located in the AL in alphabetical order." then the dataframe should order Player Name first then Player ID "         name   id
0    Shohei Otani  12301
1  Bryce Harper  48511"
11. Do not perform any string operations or combinations on columns if it is not ABSOLUTELY necessary.
    For example:
        - If the input request asks for someone's full name, and in the schema we have "first_name", "middle_name", and "last name" columns, then you should provide all three columns -- first_name, middle_name, and last_name -- in the output dataframe. You should NOT combine the first name, middle name, and last name into a single column.
        - Do NOT EVER produce any sort of SQL like "s1.AdmFName1 || ' ' || s1.AdmLName1" where you combine string columns

### OUTPUT FORMAT
{expectations}

Your output should contain:
    1. "cols_io_connection": A dictionary that ties words in the input request to expected output columns (the columns that will appear in the dataframe resulting from the SQL) in the SQL query, in the same order as they are requested in the input query. 
    2. "full_sql_query": The full SQL query associated with the input request, ready for execution on the underlying database

Your output should be of the following json format: 
  {{
    "cols_io_connection": [
        {{
            "input_words": <str: words in the input query>,
            "related_column": <str: the column related to the input word(s)>,
            "rationale": <str: rationale for the connection>
        }},
        ...
        {{
            "input_words": <str: words in the input query>,
            "related_column": <str: the column related to the input word(s)>,
            "rationale": <str: rationale for the connection>
        }},
    ],
    "full_sql_query": <str: the full SQL query>
  }}
  
"""

    USER_PROMPT = f"""### OUTPUT
{input_query}
<OUTPUT>: """
        
    res = oai_call(SYSTEM_PROMPT, USER_PROMPT, model=model, backup_model=backup_model, temp=temp, n=n)
    return res, SYSTEM_PROMPT, USER_PROMPT

def get_best_result(input_query, dfs, model, temp=0.001, n=1):
    SYSTEM_PROMPT = f"""### TASK
You are tasked with determining which dataframe best answers an input question.

You will be provided:
- An input natural language query
- A list of output dataframes

You should look at the input query and the dataframes and choose a single dataframe that best answers the input question.

### OUTPUT FORMAT
As output, you will respond with three values:
    1. "dataframe_index": The index of the dataframe in the original list of dataframes provided
    2. "rationale": An explanation of your choice 

Please respond with a JSON object structured as follows:
{{
    "dataframe_index": <int: the index of the best dataframe>,
    "rationale": <str: the reasoning behind the choice>
}}

YOU MUST RESPOND WITH ONE AND ONLY ONE DATAFRAME. THE INDEX MUST MATCH THE INDEX FROM THE LIST ORIGINALLY PROVIDED.

"""
    
    USER_PROMPT = f"""### OUTPUT
<INPUT QUERY>
{input_query}
<DATAFRAMES>
{dfs}
<OUTPUT>: """
    
    res = oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n)
    return res

def is_string(value):
    if value is None:
        return False
    try:
        float(value)
        return False
    except ValueError:
        return True

def embed_unique_values(db_file, schema_ai):
    batch_size = 100

    for table_name, columns in schema_ai.items():
        for column_name, column_info in columns.items():
            unique_values = get_unique_values(db_file, table_name, column_name)
            if all(is_string(value) for value in unique_values):
                total_embeddings = []
                for i in range(0, len(unique_values), batch_size):
                    batch = unique_values[i:i + batch_size]
                    batch_embeddings = [embed_text(value) for value in batch]
                    total_embeddings.extend(batch_embeddings)
                schema_ai[table_name][column_name]['embeddings'] = total_embeddings
            else:
                schema_ai[table_name][column_name]['embeddings'] = []

    return schema_ai

def run_embedding(db_file, schema_ai):
    embeddings_result = embed_unique_values(db_file, schema_ai)
    return embeddings_result

def find_closest_embeddings(input_query, schema_ai, db_file, table_name, column_name):
    if not len(schema_ai[table_name][column_name]['embeddings']):
        return schema_ai[table_name][column_name]['samples']
    query_embedding = embed_text(input_query)
    embeddings = np.array(schema_ai[table_name][column_name]['embeddings'])
    similarities = cosine_similarity([query_embedding], embeddings)
    closest_indices = np.argsort(-similarities[0])[:5]  
    unique_values = get_unique_values(db_file, table_name, column_name)
    closest_values = [unique_values[i] for i in closest_indices]
    return closest_values

def get_unique_values(db_file, table_name, column_name):
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    query = f"SELECT DISTINCT `{column_name}` FROM {table_name}"
    try:
        cursor.execute(query)
        results = cursor.fetchall()
        unique_values = [row[0] for row in results]
        return unique_values
    except sqlite3.Error as e:
        return []
    finally:
        conn.close()
        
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

def augment_db_info(db_info, base_directory):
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
    return db_info

def find_join_keys(data, db_name, table_names):
    if len(table_names) < 2:
        return []
    db = next((item for item in data if item["db_id"] == db_name), None)
    if not db:
        return "Database not found"
    relevant_tables = [table for table in table_names if table in db["table_names_original"]]
    if not relevant_tables:
        return "No matching tables found"
    join_keys = []
    table_index_to_name = {i: name for i, name in enumerate(db["table_names_original"])}
    for fk in db["foreign_keys"]:
        source_column_index, target_column_index = fk[0], fk[1]
        source_table_index, target_table_index = db["column_names_original"][source_column_index][0], db["column_names_original"][target_column_index][0]
        source_table_name, target_table_name = table_index_to_name[source_table_index], table_index_to_name[target_table_index]
        if source_table_name in relevant_tables and target_table_name in relevant_tables:
            source_column_name, target_column_name = db["column_names_original"][source_column_index][1], db["column_names_original"][target_column_index][1]
            join_keys.append([(source_table_name, source_column_name), (target_table_name, target_column_name)])
    return join_keys

def extract_selected_tables_and_columns(selected_tables, original_data):
    extracted_data = {}
    for table, columns in selected_tables.items():
        if table in original_data:
            extracted_data[table] = {}
            for column in columns:
                if column in original_data[table]:
                    column_data = original_data[table][column]
                    if 'metadata' in column_data:
                        column_data['metadata'] = re.sub(r'\s+', ' ', column_data['metadata'].replace('\n', ' ')).strip()
                    extracted_data[table][column] = column_data
    return extracted_data

def extract_entries(sql_source_path, json_source_path, sql_target_path, json_target_path, start=770, num_samples=100, step_size=1):
    with open(sql_source_path, 'r') as sql_file:
        sql_lines = sql_file.readlines()
    with open(json_source_path, 'r') as json_file:
        json_entries = json.load(json_file)
    indices = range(start, start + num_samples * step_size, step_size)
    selected_sql_lines = [sql_lines[i] for i in indices if i < len(sql_lines)]
    selected_json_entries = [json_entries[i] for i in indices if i < len(json_entries)]
    with open(sql_target_path, 'w') as sql_file:
        sql_file.writelines(selected_sql_lines)
    with open(json_target_path, 'w') as json_file:
        json.dump(selected_json_entries, json_file, indent=4)

def clean_samples_in_dict(data, char_limit=100):
    def truncate_sample(sample):
        """Helper function to truncate a sample if it exceeds char_limit."""
        return sample if len(str(sample)) <= char_limit else f"{str(sample)[:char_limit]}..."

    def process_dict(d):
        """Recursively process the dictionary to clean samples."""
        for key, value in d.items():
            if isinstance(value, dict):
                process_dict(value)
            elif key == 'samples':
                d[key] = [truncate_sample(sample) for sample in value]
    process_dict(data)
    return data
 
def clean_schema(schema_str, char_limit=100):
    import re
    pattern = re.compile(r"Samples: \[([^\]]+)\]")
    def truncate_samples(match):
        samples = match.group(1).split(', ')
        filtered_samples = [sample if len(sample) <= char_limit else f"{sample[:char_limit]}..." for sample in samples]
        return f"Samples: [{', '.join(filtered_samples)}]"
    cleaned_schema = re.sub(pattern, truncate_samples, schema_str)
    return cleaned_schema

def query_database(db_path, query):
    time_limit_ms = 10000
    def progress_handler():
        current_time = time.perf_counter()
        ptime = (start_time + time_limit_ms / 1000) - current_time
        print(f"Timer: {ptime}", flush=True)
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
        truncated = False

        df = pd.DataFrame(rows, columns=[desc[0] for desc in cursor.description])
        conn.close()
        return True, df

    except Exception as e:
        return False, str(traceback.format_exception_only(e))

def execute_and_correct_query(input_query, schema, sql_query, expected_cols, expected_rows, db_path, model, max_attempts=10, temp=1.):
    attempt = 0
    while attempt < max_attempts:
        corrected = False
        attempt += 1
        try:
            if expected_rows != -999:
                expectations =  f"Your SQL query should yield a dataframe containing {expected_cols} columns and {expected_rows} rows when executed on the underlying database."
            else:
                expectations = f"Your SQL query should yield a dataframe containing {expected_cols} columns when executed on the underlying database."

            success, result = query_database(db_path, sql_query)
            if not success:
                print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Error", flush=True)
                corrected_queries = correct_query_true_negative(input_query=input_query, schema=schema, sql_query=sql_query, error_message=result, expectations=expectations, temp=temp, model=model, n=5)
                for corrected_query in corrected_queries:
                    sql_query = corrected_query['revised_sql']
                    success, result = query_database(db_path, sql_query)
                    if success:
                        corrected = True
                        break
            else:
                if not len(result):
                    print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Empty df", flush=True)
                    corrected_queries = correct_query_empty_df(input_query=input_query, 
                                                            schema=schema, 
                                                            sql_query=sql_query, 
                                                            df=result, 
                                                            expectations=expectations,
                                                            temp=temp, 
                                                            model=model, 
                                                            n=5)
                    for corrected_query in corrected_queries:
                        sql = corrected_query['revised_sql']
                        success, res = query_database(db_path, sql)
                        if success:
                            sql_query = sql
                            result = res
                            if len(result):
                                corrected = True
                                break 

                if len(result) and result.isnull().values.all():
                    print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Null", flush=True)
                    corrected_queries = correct_query_null_df(input_query=input_query, schema=schema, sql_query=sql_query, df=result, expectations=expectations, temp=temp, model=model, n=5)
                    for corrected_query in corrected_queries:
                        sql = corrected_query['revised_sql']
                        success, res = query_database(db_path, sql)
                        if success:
                            sql_query = sql
                            result = res
                            if not result.isnull().values.all():
                                corrected = True
                                break 
                
                if len(result) and (len(result.columns) > expected_cols):
                    print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Cols over, {len(result.columns)} > {expected_cols}", flush=True)
                    corrected_queries = correct_query_cols_over(input_query=input_query, 
                                                            schema=schema, 
                                                            sql_query=sql_query, 
                                                            df=result, 
                                                            expected_cols=expected_cols,
                                                            expectations=expectations,
                                                            temp=temp, 
                                                            model=model,
                                                            n=5)
                    for corrected_query in corrected_queries:
                        sql = corrected_query['revised_sql']
                        success, res = query_database(db_path, sql)
                        if success:
                            if (not res.isnull().values.all()) and (len(res)):
                                sql_query = sql
                                result = res
                            if (len(res.columns) == expected_cols):
                                corrected = True
                                break 

                if len(result) and (len(result.columns) < expected_cols):
                    print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Cols under, {len(result.columns)} < {expected_cols}", flush=True)
                    corrected_queries = correct_query_cols_under(input_query=input_query, 
                                                            schema=schema, 
                                                            sql_query=sql_query, 
                                                            df=result, 
                                                            expected_cols=expected_cols,
                                                            expectations=expectations,
                                                            temp=temp, 
                                                            model=model,
                                                            n=5)
                    for corrected_query in corrected_queries:
                        sql = corrected_query['revised_sql']
                        success, res = query_database(db_path, sql)
                        if success:
                            if (not res.isnull().values.all()) and (len(res)):
                                sql_query = sql
                                result = res
                            if (len(res.columns) == expected_cols):
                                corrected = True
                                break
                if corrected:
                    print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Corrected!")
                    break
        except Exception as e:
            print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Correction error: {str(e)}, {success}, {result}", flush=True)
            continue

    return sql_query, result

def load_data_from_json(file_path):
    with open(file_path, 'r') as file:
        return json.load(file)
    
def write_data_to_json(data, file_path):
    with open(file_path, 'w') as file:
        json.dump(data, file, indent=4)

def flex_colrow(json_string):
    cols_pattern = r'"num_cols"\s*:\s*(-?\d+)'
    rows_pattern = r'"num_rows"\s*:\s*(-?\d+)'
    num_cols = re.search(cols_pattern, json_string)
    num_rows = re.search(rows_pattern, json_string)
    num_cols_value = int(num_cols.group(1)) if num_cols else None
    num_rows_value = int(num_rows.group(1)) if num_rows else None
    return num_cols_value, num_rows_value

def process_query(index, new_data, schemas, generation_model, backup_generation_model, correction_model, estimation_model, db_path):
    global idx
    idx = index
    try:
        db_file = f"{db_path}/{new_data['db_id']}/{new_data['db_id']}.sqlite"
        schema, schema_ns, schema_ai, schema_dbi = schemas[new_data['db_id']]
        schema = clean_schema(schema, char_limit=50)
        schema_ai = clean_samples_in_dict(schema_ai, char_limit=50)
        schema = format_db_info(schema_ai)
        input_query = format_input(new_data['question'], new_data['evidence'])
        ########################## ollama changes ######################################
        if new_data['evidence']:
            input_query_ollama = new_data['evidence'] + new_data['question']
        else:
            input_query_ollama = new_data['question']
        schema_ollama = get_sqlite_schema(db_file, include_samples=False)

        try:
            colrow_estimate = []
            for i in range(3):
                cre = estimate_rows_cols_ft(input_query,
                                            schema=schema, 
                                            temp=0.001, 
                                            model=estimation_model, 
                                            n=1)
                if estimation_model in ['gpt-3.5-turbo', 'gpt-4o', 'gpt-4o-2024-08-06', 'gpt-4-turbo']:
                    cre = json.dumps(cre)
                expected_cols, expected_rows = flex_colrow(cre)
                cre = {'num_cols': expected_cols, 'num_rows': expected_rows}
                colrow_estimate.append(cre)
            col_counts = Counter(entry['num_cols'] for entry in colrow_estimate)
            row_counts = Counter(entry['num_rows'] for entry in colrow_estimate)
            expected_cols = col_counts.most_common(1)[0][0]
            expected_rows = row_counts.most_common(1)[0][0]
            colrow_estimate = {'num_cols': expected_cols, 'num_rows': expected_rows} 
        except Exception as e:
            print(f"Estimation error {idx}: {str(e)}", flush=True)
            colrow_estimate = estimate_rows_cols_ft(input_query,
                                                    schema=schema, 
                                                    temp=0.001, 
                                                    model=estimation_model, 
                                                    n=1)
            if estimation_model in ['gpt-3.5-turbo', 'gpt-4o', 'gpt-4o-2024-08-06', 'gpt-4-turbo']:
                colrow_estimate = json.dumps(colrow_estimate)
            expected_cols, expected_rows = flex_colrow(colrow_estimate)
            colrow_estimate = {'num_cols': expected_cols, 'num_rows': expected_rows}

        if expected_rows != -999:
            expectations =  f"Your SQL query should yield a dataframe containing {expected_cols} columns and {expected_rows} rows when executed on the underlying database."
        else:
            expectations = f"Your SQL query should yield a dataframe containing {expected_cols} columns when executed on the underlying database."

        try:
            sqls = []
            for i in range(3):
                # sql, sp, up = generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
                # sqls.append(flexibly_parse_json(sql))
                ########################## ollama changes ######################################
                sql, sp, up = generate_query_ollama(input_query_ollama, schema_ollama, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
                sqls.append(flexibly_parse_json(sql))
            df_counts = {}
            df_sqls = {}
            for sql in sqls:
                success, result = query_database(db_file, sql)
                if isinstance(result, pd.DataFrame):
                    result_str = result.to_string(index=False, header=False)
                    if result_str in df_counts:
                        df_counts[result_str] += 1
                    else:
                        df_counts[result_str] = 1
                        df_sqls[result_str] = sql
            mfres = max(df_counts, key=df_counts.get)
            sql = df_sqls[mfres]
        except Exception as e:
            print(f"MCS {idx} Failed: {str(e)}", flush=True)
            # sql, sp, up = generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
            # sql = flexibly_parse_json(sql)
            ########################## ollama changes ######################################
            sql, sp, up = generate_query_ollama(input_query_ollama, schema_ollama, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
            sql = flexibly_parse_json(sql)

            if sql=="Error":
                # sql, sp, up = generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
                # sql = flexibly_parse_json(sql)
                ########################## ollama changes ######################################
                sql, sp, up = generate_query_ollama(input_query_ollama, schema_ollama, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
                sql = flexibly_parse_json(sql)

        sql, result = execute_and_correct_query(input_query=input_query, 
                                                schema=schema_ai,
                                                sql_query=sql,
                                                expected_cols=expected_cols,
                                                expected_rows=expected_rows,
                                                model=correction_model,
                                                db_path=f"{db_path+new_data['db_id']}/{new_data['db_id']}.sqlite", 
                                                max_attempts=5)
        
        ### FIRST CHECK
        if isinstance(result, pd.DataFrame) and not result.empty:
            print(f"Query {idx} Done\n", flush=True)
        else:
            print(f"Query {idx} Failed\n", flush=True)
            # sql, sp, up = generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=1.0)
            # sql = flexibly_parse_json(sql)
            ########################## ollama changes ######################################
            sql, sp, up = generate_query_ollama(input_query_ollama, schema_ollama, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
            sql = flexibly_parse_json(sql)

            if sql=="Error":
                # sql, sp, up = generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=1.0)
                # sql = flexibly_parse_json(sql)
                ########################## ollama changes ######################################
                sql, sp, up = generate_query_ollama(input_query_ollama, schema_ollama, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
                sql = flexibly_parse_json(sql)
            sql, result = execute_and_correct_query(input_query=input_query, 
                                                schema=schema_ai,
                                                sql_query=sql,
                                                expected_cols=expected_cols,
                                                expected_rows=expected_rows,
                                                model=correction_model,
                                                db_path=f"{db_path+new_data['db_id']}/{new_data['db_id']}.sqlite", 
                                                max_attempts=10)
            print(f"Query {idx}, Regen Done\n", flush=True)

        ### SECOND CHECK
        if isinstance(result, pd.DataFrame) and not result.empty:
            pass
        else:
            print(f"Query {idx} Twice Failed\n", flush=True)
            # sql, sp, up = generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=1.0)
            # sql = flexibly_parse_json(sql)
            ########################## ollama changes ######################################
            sql, sp, up = generate_query_ollama(input_query_ollama, schema_ollama, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
            sql = flexibly_parse_json(sql)
            if sql=="Error":
                # sql, sp, up = generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=1.0)
                # sql = flexibly_parse_json(sql)
                ########################## ollama changes ######################################
                sql, sp, up = generate_query_ollama(input_query_ollama, schema_ollama, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
                sql = flexibly_parse_json(sql)
            sql, result = execute_and_correct_query(input_query=input_query, 
                                                schema=schema_ai,
                                                sql_query=sql,
                                                expected_cols=expected_cols,
                                                expected_rows=expected_rows,
                                                model=correction_model,
                                                db_path=f"{db_path+new_data['db_id']}/{new_data['db_id']}.sqlite", 
                                                max_attempts=10)
            print(f"Query {idx}, Second Regen Done\n", flush=True)

        ### THIRD CHECK
        if isinstance(result, pd.DataFrame) and not result.empty:
            pass
        else:
            print(f"Query {idx} Thrice Failed\n", flush=True)
            # sql, sp, up = generate_query(input_query, schema_ai, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.7)
            # sql = flexibly_parse_json(sql)
            ########################## ollama changes ######################################
            sql, sp, up = generate_query_ollama(input_query_ollama, schema_ollama, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
            sql = flexibly_parse_json(sql)
            if sql=="Error":
                # sql, sp, up = generate_query(input_query, schema_ai, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.7)
                # sql = flexibly_parse_json(sql)
                ########################## ollama changes ######################################
                sql, sp, up = generate_query_ollama(input_query_ollama, schema_ollama, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1)
                sql = flexibly_parse_json(sql)
            sql, result = execute_and_correct_query(input_query=input_query, 
                                                schema=schema_ai,
                                                sql_query=sql,
                                                expected_cols=expected_cols,
                                                expected_rows=expected_rows,
                                                model=correction_model,
                                                db_path=f"{db_path+new_data['db_id']}/{new_data['db_id']}.sqlite", 
                                                max_attempts=10)
            print(f"Query {idx}, Third Regen Done\n", flush=True)

        return new_data['question'], sql, result, sp, up
    except Exception as e:
        print(f"{idx:} Core error, {str(e)}")
        return str(e), str(e), str(e), str(e), str(e)