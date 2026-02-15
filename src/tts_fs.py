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
import threading
import time
import tiktoken
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import AsyncOpenAI, OpenAI
from tqdm import tqdm
from .observability import create_query_logger
import configparser
import numpy as np
from jinja2 import Template
from pydantic import BaseModel
from typing import List

# import cosine_similarity
from sklearn.metrics.pairwise import cosine_similarity

encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
calls = 0
idx = -999
client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ.get("OPENROUTER_API_KEY"), timeout=600.0)
sync_client = OpenAI(timeout=600.0)  # Keep sync client for embeddings if needed

# Pydantic models
class ColumnConnection(BaseModel):
    input_words: str
    related_column: str
    rationale: str

class SQLResponse(BaseModel):
    cols_io_connection: List[ColumnConnection]
    full_sql_query: str

import anthropic
anthropic_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

async def process_batch(task_args, batch_start, batch_size, process_query, pool_size, results, query_timeout=None):
    """Process a batch of tasks using asyncio for concurrent execution.

    Args:
        task_args: List of argument tuples for the worker function
        batch_start: Starting index for this batch
        batch_size: Number of tasks to process in this batch
        process_query: Async worker function to process individual tasks
        pool_size: Maximum number of concurrent tasks (used as semaphore limit)
        results: List to extend with batch results
        query_timeout: Optional timeout in seconds for each individual query

    Returns:
        Updated results list with batch results appended
    """
    batch_end = min(batch_start + batch_size, len(task_args))
    batch = task_args[batch_start:batch_end]

    # Create semaphore to limit concurrency to pool_size
    semaphore = asyncio.Semaphore(pool_size)

    async def limited_task(args):
        async with semaphore:
            if query_timeout is not None:
                try:
                    return await asyncio.wait_for(process_query(*args), timeout=query_timeout)
                except asyncio.TimeoutError:
                    # Extract query index from args (first element)
                    query_index = args[0] if args else "unknown"
                    print(f"Query {query_index} timed out after {query_timeout} seconds")
                    # For runner.py (process_query): 11 args
                    # Returns: (question, sql, result, system_prompt, user_prompt)
                    error_msg = f"Query timeout after {query_timeout}s"
                    item = args[1] if len(args) > 1 else {}
                    question = item.get('question', '') if isinstance(item, dict) else ''
                    return (question, error_msg, error_msg, error_msg, error_msg)
            else:
                return await process_query(*args)

    # Run all tasks concurrently with semaphore limiting max parallel execution
    batch_results = await asyncio.gather(*[limited_task(args) for args in batch])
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
    response = sync_client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding

def cosine_similarity_score(df1, df2):
    return cosine_similarity(df1, df2)[0][0]


async def oai_call(system_prompt, user_prompt, model, temp=0.001, n=1, backup_model='gpt-4o-2024-08-06', effort='low'):
    raw_response_json = None
    try:

        if model in ['gpt-3.5-turbo', 'gpt-4-turbo', 'gpt-4o-2024-08-06', 'gpt-4o', 'gpt-4o-mini', 'gpt-4.1', 'gpt-4.1-mini',
                     'gpt-4.1-nano']:
            response = await client.chat.completions.create(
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
            try:
                raw_response_json = response.model_dump_json(indent=2)
            except:
                raw_response_json = str(response)
            if n == 1:
                out = json.loads(response.choices[0].message.content)
            else:
                out = [json.loads(response.choices[i].message.content) for i in range(len(response.choices))]

        elif model in ['gpt-5', 'gpt-5-mini', 'gpt-5-nano', 'o3', 'o3-mini','o4-mini']:
            response = await client.responses.parse(
                model=model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                text={
                    "format":{
                        "type": "json_object"
                    }
                },
                reasoning={ "effort": effort, 'summary': 'detailed'}
            )
            try:
                raw_response_json = response.model_dump_json(indent=2)
            except:
                raw_response_json = str(response)
            out = json.loads(response.output[-1].content[0].text)
            # this is a hack to make the output consistent with the other models (but actually we need to run for n times or something)
            if n > 1:
                out = [out] * n

        elif model in ['claude-sonnet-4-20250514', 'claude-opus-4-20250514']:

            thinking_budgets = {'low': 1024, 'high': 4096}

            params = {
                "model": model,
                "max_tokens": 8000,
                "system": system_prompt,
                "messages": [{"role": "user", "content": [{"type": "text", "text": user_prompt}]}]
            }

            if effort in thinking_budgets:
                params["thinking"] = {"type": "enabled", "budget_tokens": thinking_budgets[effort]}

            response = anthropic_client.messages.create(**params)
            try:
                raw_response_json = response.model_dump_json(indent=2)
            except:
                raw_response_json = str(response)

            # Parse using structured output approach
            response_data = await client.responses.parse(
                model="gpt-4o",
                input=[
                    {"role": "system", "content": "Extract the json object from the following response. There should be only one json object in the response."},
                    {"role": "user", "content": response.content[-1].text}
                ],
                text={
                    "format":{
                        "type": "json_object"
                    }
                }
            )
            out = json.loads(response_data.output[-1].content[0].text)
        else:
            # print("Not this model")
            response = await client.chat.completions.create(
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
            try:
                raw_response_json = response.model_dump_json(indent=2)
            except:
                raw_response_json = str(response)
            if n == 1:
                out = response.choices[0].message.content
            else:
                out = [response.choices[i].message.content for i in range(len(response.choices))]

    except Exception as e:
        print(f"\t{idx}: Error: {e}", flush=True)
        print(f"\t{idx}: Switching to {backup_model}", flush=True)
        response = await client.chat.completions.create(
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
        try:
            raw_response_json = response.model_dump_json(indent=2)
        except:
            raw_response_json = str(response)
        if n == 1:
            out = json.loads(response.choices[0].message.content)
        else:
            out = [json.loads(response.choices[i].message.content) for i in range(len(response.choices))]


    return out, raw_response_json

#######################################################################################

async def correct_query_cols_under(input_query, schema, sql_query, df, expected_cols, expectations, model, temp=0.001, n=1, effort='low'):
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

    res, raw_response_json = await oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n, effort=effort)
    return res, raw_response_json

#######################################################################################

async def correct_query_cols_over(input_query, schema, sql_query, df, expected_cols, expectations, model, temp=0.001, n=1, effort='low'):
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
    
    res, raw_response_json = await oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n, effort=effort)
    return res, raw_response_json

#######################################################################################

async def correct_query_null_df(input_query, schema, sql_query, df, expectations, model, temp=0.001, n=1, effort='low'):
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
    
    res, raw_response_json = await oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model,n=n, effort=effort)
    return res, raw_response_json

#######################################################################################

async def correct_query_empty_df(input_query, schema, sql_query, df, expectations, model, temp=0.001, n=1, effort='low'):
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
    
    res, raw_response_json = await oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n, effort=effort)
    return res, raw_response_json

#######################################################################################

async def correct_query_true_negative(input_query, schema, sql_query, error_message, expectations, model, temp, n=1, effort='low'):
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

    res, raw_response_json = await oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n, effort=effort)
    return res, raw_response_json

#######################################################################################

async def estimate_rows_cols_ft(input_query, schema, model, temp=0.001, n=1, effort='low'):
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

    res, raw_response_json = await oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n, effort=effort)
    return res, raw_response_json

#######################################################################################

async def generate_query(input_query, schema, expectations, model, backup_model, temp=0.001, n=1, few_shot="", effort='low'):
    """Generate SQL query using Jinja2 template for cleaner prompt management."""
    # Load and render the template
    if model == "ft:gpt-4o-2024-05-13:distyl-ai::9lA8FJcU":
        template_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'prompts', 'sql_generation_finetuned.jinja2')

        with open(template_path, 'r') as f:
            template_content = f.read()
        
        template = Template(template_content)
        SYSTEM_PROMPT = template.render(
            schema=schema,
            expectations=expectations
        )
    else:
        template_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'prompts', 'sql_generation.jinja2')
    
        with open(template_path, 'r') as f:
            template_content = f.read()
        
        template = Template(template_content)
        SYSTEM_PROMPT = template.render(
            schema=schema,
            few_shot_examples=few_shot.strip() if few_shot.strip() else None,
            expectations=expectations
        )

    USER_PROMPT = f"""### OUTPUT
{input_query}
<OUTPUT>: """
        
    res, raw_response_json = await oai_call(SYSTEM_PROMPT, USER_PROMPT, model=model, backup_model=backup_model, temp=temp, n=n, effort=effort)
    return res, SYSTEM_PROMPT, USER_PROMPT, raw_response_json

async def get_best_result(input_query, dfs, model, temp=0.001, n=1, effort='low'):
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
    
    res, raw_response_json = await oai_call(SYSTEM_PROMPT, USER_PROMPT, temp=temp, model=model, n=n, effort=effort)
    return res, raw_response_json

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

# Simple connection pool - stores one connection per database file
_connection_pool = {}
_pool_lock = threading.Lock()

def initialize_connections(db_path, db_ids):
    """Pre-open all database connections at the start. Call this before processing queries."""
    with _pool_lock:
        print(f"\n{'='*60}", flush=True)
        print(f"Initializing {len(db_ids)} database connections...", flush=True)
        print(f"{'='*60}", flush=True)
        success_count = 0
        for db_id in sorted(db_ids):
            # Normalize path to handle trailing slashes consistently
            full_db_path = os.path.normpath(f"{db_path}/{db_id}/{db_id}.sqlite")
            if full_db_path not in _connection_pool:
                try:
                    # URI mode allows read-only and shared cache for better concurrency
                    conn = sqlite3.connect(f'file:{full_db_path}?mode=ro', uri=True, check_same_thread=False)
                    _connection_pool[full_db_path] = conn
                    print(f"  ✓ {db_id}", flush=True)
                    success_count += 1
                except Exception as e:
                    print(f"  ✗ {db_id}: {e}", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"Successfully opened {success_count}/{len(db_ids)} connections\n", flush=True)

def get_connection(db_path):
    """Get a pre-opened connection for a database file."""
    # Normalize path to match how it was stored during initialization
    db_path = os.path.normpath(db_path)

    with _pool_lock:
        if db_path not in _connection_pool:
            # Fallback: create connection if it wasn't pre-initialized
            print(f"Warning: Connection not pre-initialized for {os.path.basename(db_path)}, creating now...", flush=True)
            conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True, check_same_thread=False)
            _connection_pool[db_path] = conn
        return _connection_pool[db_path]

def close_all_connections():
    """Close all pooled database connections. Call this at the end of your run."""
    with _pool_lock:
        print(f"Closing {len(_connection_pool)} database connections...", flush=True)
        for db_path, conn in _connection_pool.items():
            try:
                conn.close()
                print(f"  ✓ Closed {os.path.basename(db_path)}", flush=True)
            except Exception as e:
                print(f"  ✗ Error closing {os.path.basename(db_path)}: {e}", flush=True)
        _connection_pool.clear()
        print("All database connections closed.\n", flush=True)

def query_database(db_path, query):
    time_limit_ms = 10000

    def progress_handler():
        current_time = time.perf_counter()
        if current_time > (start_time + time_limit_ms / 1000):
            return 1  # Non-zero cancels the query
        return 0

    try:
        # Use pooled connection instead of creating new one each time
        conn = get_connection(db_path)

        # Set up progress handler to cancel long-running queries
        conn.set_progress_handler(progress_handler, 100000000)
        start_time = time.perf_counter()

        cursor = conn.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()

        # Clear progress handler after successful execution
        conn.set_progress_handler(None, 0)

        df = pd.DataFrame(rows, columns=[desc[0] for desc in cursor.description])
        # Don't close the connection - it's pooled and will be reused!
        return True, df

    except Exception as e:
        # Clear progress handler on error to avoid affecting future queries
        try:
            conn.set_progress_handler(None, 0)
        except:
            pass
        return False, str(traceback.format_exception_only(e))

def evaluate_single_query_accuracy(query_index, query_data, db_base_path, predicted_sql):
    """
    Evaluate accuracy for a single query using the EXACT same get_results() function
    from tts_evaluation.py. Uses unique temporary files to avoid multiprocessing collisions.
    
    Args:
        query_index: The index of this query (0, 1, 2...)
        query_data: The query entry from dev.json
        db_base_path: Base path to database directory (e.g., "/path/to/data/")
        predicted_sql: The predicted SQL (just the SQL, not formatted)
    
    Returns:
        (is_correct, gt_success, error_message)
    """
    import tempfile
    import os
    import time
    import random
    
    try:
        # Import the exact evaluation function we use at the end
        from .tts_evaluation import get_results
        
        # Create unique temporary directory per query to avoid multiprocessing collisions
        # Use query_index, timestamp, and random number for uniqueness
        unique_suffix = f"{query_index}_{int(time.time()*1000)}_{random.randint(1000,9999)}"
        
        with tempfile.TemporaryDirectory(prefix=f"query_eval_{unique_suffix}_") as temp_dir:
            # Create unique temporary files
            temp_dev_path = os.path.join(temp_dir, f"dev_{unique_suffix}.json")
            temp_predict_path = os.path.join(temp_dir, f"predict_{unique_suffix}.json")
            
            # Create a temporary dev.json with just this one query
            temp_dev_data = [query_data]  # Single query in array
            
            with open(temp_dev_path, 'w') as f:
                json.dump(temp_dev_data, f, indent=2)
            
            # Create temporary predict.json with this query's prediction
            # Format exactly like runner.py line 108
            formatted_sql = f"{predicted_sql}\t----- bird -----\t{query_data['db_id']}"
            temp_predict_data = {
                "0": [formatted_sql]  # Single prediction in array, index "0"
            }
            
            with open(temp_predict_path, 'w') as f:
                json.dump(temp_predict_data, f, indent=2)
            
            # Call the EXACT same function used at the end of runner.py
            results = get_results(db_base_path, temp_dev_path, temp_predict_path)
            
            # results is a dict like {0: 1.0} or {0: 0.0}
            accuracy_score = results.get(0, 0.0)  # Index 0 since we only have one query
            is_correct = accuracy_score > 0.0
            
            return is_correct, True, f"Accuracy score: {accuracy_score}"
            
    except Exception as e:
        return False, False, f"Evaluation error: {str(e)}"

async def execute_and_correct_query(input_query, schema, sql_query, expected_cols, expected_rows, db_path, model, max_attempts=10, temp=1., logger=None, effort='low'):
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
                if logger:
                    logger.log_correction_attempt(attempt, "sql_error", sql_query, "", False, str(result))
                else:
                    print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Error", flush=True)
                corrected_queries, correction_raw_response = await correct_query_true_negative(input_query=input_query, schema=schema, sql_query=sql_query, error_message=result, expectations=expectations, temp=temp, model=model, n=5, effort=effort)
                for corrected_query in corrected_queries:
                    new_sql = corrected_query['revised_sql']
                    success, test_result = query_database(db_path, new_sql)
                    if success:
                        if logger:
                            logger.log_correction_attempt(attempt, "sql_error", sql_query, new_sql, True, "", correction_raw_response)
                        sql_query = new_sql
                        result = test_result
                        corrected = True
                        break
                    elif logger:
                        logger.log_correction_attempt(attempt, "sql_error", sql_query, new_sql, False, str(test_result), correction_raw_response)
            else:
                if not len(result):
                    if logger:
                        logger.log_correction_attempt(attempt, "empty_df", sql_query, "", False, "Empty dataframe")
                    else:
                        print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Empty df", flush=True)
                    corrected_queries, correction_raw_response = await correct_query_empty_df(input_query=input_query,
                                                            schema=schema,
                                                            sql_query=sql_query,
                                                            df=result,
                                                            expectations=expectations,
                                                            temp=temp,
                                                            model=model,
                                                            n=5,
                                                            effort=effort)
                    for corrected_query in corrected_queries:
                        sql = corrected_query['revised_sql']
                        success, res = query_database(db_path, sql)
                        if success:
                            sql_query = sql
                            result = res
                            if len(result):
                                if logger:
                                    logger.log_correction_attempt(attempt, "empty_df", sql_query, sql, True, "", correction_raw_response)
                                corrected = True
                                break
                        elif logger:
                            logger.log_correction_attempt(attempt, "empty_df", sql_query, sql, False, str(res), correction_raw_response) 

                if len(result) and result.isnull().values.all():
                    if logger:
                        logger.log_correction_attempt(attempt, "null_df", sql_query, "", False, "All null values")
                    else:
                        print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Null", flush=True)
                    corrected_queries, correction_raw_response = await correct_query_null_df(input_query=input_query, schema=schema, sql_query=sql_query, df=result, expectations=expectations, temp=temp, model=model, n=5, effort=effort)
                    for corrected_query in corrected_queries:
                        sql = corrected_query['revised_sql']
                        success, res = query_database(db_path, sql)
                        if success:
                            sql_query = sql
                            result = res
                            if not result.isnull().values.all():
                                if logger:
                                    logger.log_correction_attempt(attempt, "null_df", sql_query, sql, True, "", correction_raw_response)
                                corrected = True
                                break
                        elif logger:
                            logger.log_correction_attempt(attempt, "null_df", sql_query, sql, False, str(res), correction_raw_response) 
                
                if len(result) and (len(result.columns) > expected_cols):
                    if logger:
                        logger.log_correction_attempt(attempt, "cols_over", sql_query, "", False, f"Too many columns: {len(result.columns)} > {expected_cols}")
                    else:
                        print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Cols over, {len(result.columns)} > {expected_cols}", flush=True)
                    corrected_queries, correction_raw_response = await correct_query_cols_over(input_query=input_query,
                                                            schema=schema,
                                                            sql_query=sql_query,
                                                            df=result,
                                                            expected_cols=expected_cols,
                                                            expectations=expectations,
                                                            temp=temp,
                                                            model=model,
                                                            n=5,
                                                            effort=effort)
                    for corrected_query in corrected_queries:
                        sql = corrected_query['revised_sql']
                        success, res = query_database(db_path, sql)
                        if success:
                            if (not res.isnull().values.all()) and (len(res)):
                                sql_query = sql
                                result = res
                            if (len(res.columns) == expected_cols):
                                if logger:
                                    logger.log_correction_attempt(attempt, "cols_over", sql_query, sql, True, "", correction_raw_response)
                                corrected = True
                                break
                        elif logger:
                            logger.log_correction_attempt(attempt, "cols_over", sql_query, sql, False, str(res), correction_raw_response) 

                if len(result) and (len(result.columns) < expected_cols):
                    if logger:
                        logger.log_correction_attempt(attempt, "cols_under", sql_query, "", False, f"Too few columns: {len(result.columns)} < {expected_cols}")
                    else:
                        print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Cols under, {len(result.columns)} < {expected_cols}", flush=True)
                    corrected_queries, correction_raw_response = await correct_query_cols_under(input_query=input_query,
                                                            schema=schema,
                                                            sql_query=sql_query,
                                                            df=result,
                                                            expected_cols=expected_cols,
                                                            expectations=expectations,
                                                            temp=temp,
                                                            model=model,
                                                            n=5,
                                                            effort=effort)
                    for corrected_query in corrected_queries:
                        sql = corrected_query['revised_sql']
                        success, res = query_database(db_path, sql)
                        if success:
                            if (not res.isnull().values.all()) and (len(res)):
                                sql_query = sql
                                result = res
                            if (len(res.columns) == expected_cols):
                                if logger:
                                    logger.log_correction_attempt(attempt, "cols_under", sql_query, sql, True, "", correction_raw_response)
                                corrected = True
                                break
                        elif logger:
                            logger.log_correction_attempt(attempt, "cols_under", sql_query, sql, False, str(res), correction_raw_response)
                if corrected:
                    if logger:
                        logger.log_stage_info("correction", f"Correction successful on attempt {attempt}")
                    else:
                        print(f"\tQuery {idx}, Attempt {attempt}/{max_attempts}: Corrected!")
                    break
        except Exception as e:
            if logger:
                logger.log_stage_info("correction", f"Correction error on attempt {attempt}: {str(e)}")
            else:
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

# # Load golden schema from environment variable or use default
# golden_schema_path = os.environ.get(
#     'GOLDEN_SCHEMA_PATH',
#     "/Users/dsaluru/Desktop/BIRD/logs/oct_experiments/schema_linking/run_1/final_schema_gpt-5-nano_low.json"
# )
# print(f"Loading golden schema from: {golden_schema_path}", flush=True)
# with open(golden_schema_path, 'r') as f:
#     GOLDEN_SCHEMA = json.load(f)

async def process_query(index, new_data, schemas, generation_model, backup_generation_model, correction_model, estimation_model, db_path, run_timestamp=None, few_shot_n=0, effort='low'):
    global idx
    idx = index
    
    # Initialize logging if enabled
    logger = None
    start_time = time.time()
    last_system_prompt = ""
    last_user_prompt = ""
    try:
        config = configparser.ConfigParser()
        config.read('config.ini')
        enable_logging = config.getboolean('LOGGING', 'enable_logging', fallback=False)
        if enable_logging:
            logger = create_query_logger(index, run_timestamp)
            logger.log_query_info(
                question=new_data['question'],
                evidence=new_data.get('evidence', ''),
                db_id=new_data['db_id'],
                difficulty=new_data.get('difficulty', 'unknown'),
                ground_truth_sql=new_data.get('SQL', ''),
                question_id=new_data.get('question_id', None)
            )
    except Exception as e:
        # Don't fail the whole process if logging fails
        pass
    
    try:
        db_file = f"{db_path}/{new_data['db_id']}/{new_data['db_id']}.sqlite"
        schema, schema_ns, schema_ai, schema_dbi = schemas[new_data['db_id']]
        schema = clean_schema(schema, char_limit=50)
        schema_ai = clean_samples_in_dict(schema_ai, char_limit=50)
        schema = format_db_info(schema_ai)
        input_query = format_input(new_data['question'], new_data['evidence'])

        # # Use golden schema if available
        # # golden schema and candidate schema here
        # schema_ai = GOLDEN_SCHEMA[str(new_data['question_id'])]
        # schema = format_db_info(schema_ai)
        
        try:
            colrow_estimate = []
            estimation_raw_responses = []
            for i in range(3):
                cre, raw_response = await estimate_rows_cols_ft(input_query,
                                            schema=schema,
                                            temp=0.001,
                                            model=estimation_model,
                                            n=1,
                                            effort=effort)
                # print(f"DEBUG Query {idx} Estimation attempt {i+1}: type={type(cre)}, value={cre}")

                # Handle fine-tuned models that return JSON strings instead of dictionaries
                if isinstance(cre, str):
                    try:
                        cre = json.loads(cre)
                        # print(f"DEBUG Query {idx} Parsed JSON: {cre}")
                    except json.JSONDecodeError as e:
                        print(f"DEBUG Query {idx} Failed to parse JSON: {e}")
                        cre = {'num_cols': 1, 'num_rows': -999}  # Safe fallback

                colrow_estimate.append(cre)
                estimation_raw_responses.append(raw_response)
            # print(f"DEBUG Query {idx} Final colrow_estimate list: {colrow_estimate}")
            col_counts = Counter(entry['num_cols'] for entry in colrow_estimate)
            row_counts = Counter(entry['num_rows'] for entry in colrow_estimate)
            expected_cols = col_counts.most_common(1)[0][0]
            expected_rows = row_counts.most_common(1)[0][0]
            colrow_estimate = {'num_cols': expected_cols, 'num_rows': expected_rows}
            if logger:
                logger.log_estimation_final(colrow_estimate, 0, estimation_raw_responses)  # Duration tracking could be added 
        except Exception as e:
            if logger:
                logger.log_stage_info("estimation", f"Error: {str(e)}")
            else:
                print(f"Estimation error {idx}: {str(e)}", flush=True)
            colrow_estimate, fallback_raw_response = await estimate_rows_cols_ft(input_query,
                                                    schema=schema,
                                                    temp=0.001,
                                                    model=estimation_model,
                                                    n=1,
                                                    effort=effort)
            # print(f"DEBUG Query {idx} Fallback estimation: type={type(colrow_estimate)}, value={colrow_estimate}")

            # Handle fine-tuned models that return JSON strings instead of dictionaries
            if isinstance(colrow_estimate, str):
                try:
                    colrow_estimate = json.loads(colrow_estimate)
                    # print(f"DEBUG Query {idx} Parsed fallback JSON: {colrow_estimate}")
                except json.JSONDecodeError as e:
                    print(f"DEBUG Query {idx} Failed to parse fallback JSON: {e}")
                    colrow_estimate = {'num_cols': 1, 'num_rows': -999}  # Safe fallback

            # Extract expected values from the fallback estimation
            expected_cols = colrow_estimate.get('num_cols', 1)
            expected_rows = colrow_estimate.get('num_rows', -999)
            if logger:
                logger.log_estimation_final(colrow_estimate, 0, fallback_raw_response)

        if expected_rows != -999:
            expectations =  f"Your SQL query should yield a dataframe containing {expected_cols} columns and {expected_rows} rows when executed on the underlying database."
        else:
            expectations = f"Your SQL query should yield a dataframe containing {expected_cols} columns when executed on the underlying database."

        # Get few-shot examples (initialize manager per worker process for first generation only)
        few_shot_examples = ""
        if few_shot_n > 0:
            print("Using few-shot examples(inside process_query)")
            train_data_path = "/Users/dsaluru/Desktop/BIRD/data/input/train/train_with_embeddings.json"
            try:
                from src.few_shot_examples import FewShotExampleManager
                few_shot_manager = FewShotExampleManager(train_data_path, few_shot_n)
                few_shot_examples = few_shot_manager.get_examples(new_data['question'])
            except Exception as e:
                print(f"Failed to get few-shot examples for query {index}: {e}")
                few_shot_examples = ""

        # SQL Generation with full logging
        generation_start_time = time.time()
        try:
            sqls = []
            generation_data = []
            all_raw_responses = []
            for i in range(3):
                # Use few-shot examples only for the first generation (initial attempt)
                sql_response, system_prompt, user_prompt, raw_response_json = await generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1, few_shot=few_shot_examples, effort=effort)
                parsed_sql = flexibly_parse_json(sql_response)
                sqls.append(parsed_sql)
                all_raw_responses.append(raw_response_json)
                generation_data.append({
                    "attempt": i+1,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "raw_response": sql_response,
                    "raw_response_json": raw_response_json,
                    "parsed_sql": parsed_sql
                })
            
            # Test candidates and pick most consistent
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
            
            # Log generation stage
            generation_duration = (time.time() - generation_start_time) * 1000
            if logger:
                # Log the first attempt's prompts (they're all similar) and all candidates
                logger.log_generation(
                    system_prompt=generation_data[0]["system_prompt"],
                    user_prompt=generation_data[0]["user_prompt"],
                    candidates=sqls,
                    selected_sql=sql,
                    duration_ms=generation_duration,
                    raw_response_json=all_raw_responses
                )
                # Log all generation attempts
                for gen_data in generation_data:
                    logger.log_stage_info("generation", f"Initial attempt {gen_data['attempt']}: {gen_data['parsed_sql']}")
                
                # Evaluate initial generation accuracy (before any corrections)
                if 'SQL' in new_data:
                    try:
                        initial_is_correct, initial_gt_success, initial_error_msg = evaluate_single_query_accuracy(
                            query_index=index,
                            query_data=new_data,
                            db_base_path=db_path,
                            predicted_sql=sql  # This is the selected SQL before corrections
                        )
                        logger.log_initial_generation_accuracy(initial_is_correct, initial_gt_success, initial_error_msg)
                        if initial_is_correct:
                            logger.log_stage_info("generation", "Initial SQL matches ground truth")
                        else:
                            logger.log_stage_info("generation", f"Initial SQL incorrect: {initial_error_msg}")
                    except Exception as e:
                        logger.log_initial_generation_accuracy(False, False, f"Initial accuracy evaluation failed: {str(e)}")
                        logger.log_stage_info("generation", f"Initial accuracy evaluation error: {str(e)}")
            
            # Track last prompts for return value
            last_system_prompt = generation_data[0]["system_prompt"]
            last_user_prompt = generation_data[0]["user_prompt"]
        except Exception as e:
            if logger:
                logger.log_stage_info("generation", f"MCS Failed: {str(e)}")
            else:
                print(f"MCS {idx} Failed: {str(e)}", flush=True)
            sql_response, system_prompt, user_prompt, raw_response_json = await generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1, effort=effort)
            sql = flexibly_parse_json(sql_response)
            last_system_prompt = system_prompt
            last_user_prompt = user_prompt
            if logger:
                logger.log_stage_info("generation", "Fallback generation after MCS failure")
                # Create enhanced logging for generation stage tracking
                enhanced_candidates = [{"sql": sql, "stage": "fallback_after_mcs"}]
                logger.log_generation(system_prompt, user_prompt, enhanced_candidates, sql, 0)
            if sql=="Error":
                sql_response, system_prompt, user_prompt, raw_response_json = await generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.001, n=1, effort=effort)
                sql = flexibly_parse_json(sql_response)
                last_system_prompt = system_prompt
                last_user_prompt = user_prompt
                if logger:
                    logger.log_stage_info("generation", "Second fallback generation attempt")
                    enhanced_candidates = [{"sql": sql, "stage": "fallback_retry"}]
                    logger.log_generation(system_prompt, user_prompt, enhanced_candidates, sql, 0)

        sql, result = await execute_and_correct_query(input_query=input_query,
                                                schema=schema_ai,
                                                sql_query=sql,
                                                expected_cols=expected_cols,
                                                expected_rows=expected_rows,
                                                model=correction_model,
                                                db_path=f"{db_path+new_data['db_id']}/{new_data['db_id']}.sqlite",
                                                max_attempts=5,
                                                logger=logger,
                                                effort=effort)
        
        ### FIRST CHECK
        if isinstance(result, pd.DataFrame) and not result.empty:
            if logger:
                logger.log_stage_info("execution", "Query completed successfully")
            else:
                print(f"Query {idx} Done\n", flush=True)
        else:
            if logger:
                logger.log_stage_info("execution", "Query failed, attempting regeneration")
            else:
                print(f"Query {idx} Failed\n", flush=True)
            sql_response, system_prompt, user_prompt, raw_response_json = await generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=1.0, effort=effort)
            sql = flexibly_parse_json(sql_response)
            last_system_prompt = system_prompt
            last_user_prompt = user_prompt
            if logger:
                logger.log_stage_info("generation", "First regeneration attempt")
                enhanced_candidates = [{"sql": sql, "stage": "first_regeneration"}]
                logger.log_generation(system_prompt, user_prompt, enhanced_candidates, sql, 0)
            if sql=="Error":
                sql_response, system_prompt, user_prompt, raw_response_json = await generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=1.0, effort=effort)
                sql = flexibly_parse_json(sql_response)
                last_system_prompt = system_prompt
                last_user_prompt = user_prompt
                if logger:
                    logger.log_stage_info("generation", "First regeneration retry")
                    enhanced_candidates = [{"sql": sql, "stage": "first_regeneration_retry"}]
                    logger.log_generation(system_prompt, user_prompt, enhanced_candidates, sql, 0)
            sql, result = await execute_and_correct_query(input_query=input_query,
                                                schema=schema_ai,
                                                sql_query=sql,
                                                expected_cols=expected_cols,
                                                expected_rows=expected_rows,
                                                model=correction_model,
                                                db_path=f"{db_path+new_data['db_id']}/{new_data['db_id']}.sqlite",
                                                max_attempts=10,
                                                logger=logger,
                                                effort=effort)
            if logger:
                logger.log_stage_info("execution", "First regeneration completed")
            else:
                print(f"Query {idx}, Regen Done\n", flush=True)

        ### SECOND CHECK
        if isinstance(result, pd.DataFrame) and not result.empty:
            pass
        else:
            if logger:
                logger.log_stage_info("execution", "Second attempt failed, trying third regeneration")
            else:
                print(f"Query {idx} Twice Failed\n", flush=True)
            sql_response, system_prompt, user_prompt, raw_response_json = await generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=1.0, effort=effort)
            sql = flexibly_parse_json(sql_response)
            last_system_prompt = system_prompt
            last_user_prompt = user_prompt
            if logger:
                logger.log_stage_info("generation", "Second regeneration attempt")
                enhanced_candidates = [{"sql": sql, "stage": "second_regeneration"}]
                logger.log_generation(system_prompt, user_prompt, enhanced_candidates, sql, 0)
            if sql=="Error":
                sql_response, system_prompt, user_prompt, raw_response_json = await generate_query(input_query, schema, expectations, model=generation_model, backup_model=backup_generation_model, temp=1.0, effort=effort)
                sql = flexibly_parse_json(sql_response)
                last_system_prompt = system_prompt
                last_user_prompt = user_prompt
                if logger:
                    logger.log_stage_info("generation", "Second regeneration retry")
                    enhanced_candidates = [{"sql": sql, "stage": "second_regeneration_retry"}]
                    logger.log_generation(system_prompt, user_prompt, enhanced_candidates, sql, 0)
            sql, result = await execute_and_correct_query(input_query=input_query,
                                                schema=schema_ai,
                                                sql_query=sql,
                                                expected_cols=expected_cols,
                                                expected_rows=expected_rows,
                                                model=correction_model,
                                                db_path=f"{db_path+new_data['db_id']}/{new_data['db_id']}.sqlite",
                                                max_attempts=10,
                                                logger=logger,
                                                effort=effort)
            if logger:
                logger.log_stage_info("execution", "Second regeneration completed")
            else:
                print(f"Query {idx}, Second Regen Done\n", flush=True)

        ### THIRD CHECK
        if isinstance(result, pd.DataFrame) and not result.empty:
            pass
        else:
            if logger:
                logger.log_stage_info("execution", "Third attempt failed, final regeneration")
            else:
                print(f"Query {idx} Thrice Failed\n", flush=True)
            sql_response, system_prompt, user_prompt, raw_response_json = await generate_query(input_query, schema_ai, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.7, effort=effort)
            sql = flexibly_parse_json(sql_response)
            last_system_prompt = system_prompt
            last_user_prompt = user_prompt
            if logger:
                logger.log_stage_info("generation", "Third regeneration attempt")
                enhanced_candidates = [{"sql": sql, "stage": "third_regeneration"}]
                logger.log_generation(system_prompt, user_prompt, enhanced_candidates, sql, 0)
            if sql=="Error":
                sql_response, system_prompt, user_prompt, raw_response_json = await generate_query(input_query, schema_ai, expectations, model=generation_model, backup_model=backup_generation_model, temp=0.7, effort=effort)
                sql = flexibly_parse_json(sql_response)
                last_system_prompt = system_prompt
                last_user_prompt = user_prompt
                if logger:
                    logger.log_stage_info("generation", "Third regeneration retry")
                    enhanced_candidates = [{"sql": sql, "stage": "third_regeneration_retry"}]
                    logger.log_generation(system_prompt, user_prompt, enhanced_candidates, sql, 0)
            sql, result = await execute_and_correct_query(input_query=input_query,
                                                schema=schema_ai,
                                                sql_query=sql,
                                                expected_cols=expected_cols,
                                                expected_rows=expected_rows,
                                                model=correction_model,
                                                db_path=f"{db_path+new_data['db_id']}/{new_data['db_id']}.sqlite",
                                                max_attempts=10,
                                                logger=logger,
                                                effort=effort)
            if logger:
                logger.log_stage_info("execution", "Third regeneration completed")
            else:
                print(f"Query {idx}, Third Regen Done\n", flush=True)

        # Evaluate query accuracy using the EXACT same get_results() function
        if logger and 'SQL' in new_data:
            try:
                is_correct, gt_success, error_msg = evaluate_single_query_accuracy(
                    query_index=index,
                    query_data=new_data,
                    db_base_path=db_path,  # Base path like "/path/to/data/"
                    predicted_sql=sql
                )
                logger.log_accuracy(is_correct, gt_success, error_msg)
                if is_correct:
                    logger.log_stage_info("accuracy", "Query result matches ground truth")
                else:
                    logger.log_stage_info("accuracy", f"Query result incorrect: {error_msg}")
            except Exception as e:
                logger.log_accuracy(False, False, f"Accuracy evaluation failed: {str(e)}")
                logger.log_stage_info("accuracy", f"Accuracy evaluation error: {str(e)}")

        # Finalize logging
        if logger:
            total_time_ms = (time.time() - start_time) * 1000
            success = isinstance(result, pd.DataFrame) and not result.empty
            status = "success" if success else "failed"
            logger.log_final_result(
                final_sql=sql,
                execution_success=success,
                result_preview=f"DataFrame with {len(result)} rows, {len(result.columns)} columns" if success else "Empty or failed",
                error_message="" if success else "Query execution failed"
            )
            logger.finalize(status, total_time_ms)

        return new_data['question'], sql, result, last_system_prompt, last_user_prompt
    except Exception as e:
        if logger:
            logger.log_stage_info("error", f"Core error: {str(e)}")
            logger.finalize("error", (time.time() - start_time) * 1000)
        else:
            print(f"{idx:} Core error, {str(e)}")
        return str(e), str(e), str(e), str(e), str(e)
