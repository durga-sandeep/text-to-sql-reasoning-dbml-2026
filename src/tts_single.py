# Imports
import asyncio
import configparser
import json
import os
import sys
import time
from typing import List

import numpy as np
from jinja2 import Template
from openai import AsyncOpenAI
from pydantic import BaseModel
from tqdm import tqdm

from src.observability import create_query_logger

# Add parent directory to path to avoid relative imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.tts_loading import *
from src.utils import cosine_similarity, search
from src.few_shot_examples import FewShotExampleManager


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

# Configuration path helper
def get_config_path(config_file=None):
    """Get config file path, defaulting to config_simple.ini in parent directory."""
    if config_file is None:
        return os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config_simple.ini')
    return config_file

def load_config_and_data(config_file):
    """Load configuration and initialize data structures."""
    config = configparser.ConfigParser()
    config.read(config_file)
    
    # Extract config values
    db_path = config['PATHS']['db_path']
    tables_path = config['PATHS']['tables_path']
    columns_path = config['PATHS']['columns_path']
    queries_path = config['PATHS']['queries_path']
    generation_model = config['MODELS']['generation_model']
    pool_size = int(config['PARAMETERS']['pool_size'])
    batch_size = int(config['PARAMETERS']['batch_size'])
    
    # Few-shot configuration
    few_shot_n = config.getint('PARAMETERS', 'few_shot_n', fallback=0)
    train_data_path = "/Users/dsaluru/Desktop/BIRD/data/input/train/train_with_embeddings.json"
    
    # Initialize few-shot manager
    few_shot_manager = FewShotExampleManager(train_data_path, few_shot_n)
    
    # Load test data
    test = load_data_from_json(queries_path)
    
    # Load schemas
    schemas = {}
    for directory in tqdm(os.listdir(db_path)):
        directory_path = os.path.join(db_path, directory)
        if os.path.isdir(directory_path):  
            result = process_directory(directory, db_path, columns_path)
            schemas[directory] = result
    
    print(f"Num queries: {len(test)}, Model: {generation_model}")
    if few_shot_manager.is_enabled():
        print(f"Few-shot learning enabled with {few_shot_n} examples")
    
    # # Load golden schema
    # golden_schema_path = "/Users/dsaluru/Desktop/BIRD/data/analysis/final_schema.json"
    # with open(golden_schema_path, 'r') as f:
    #     golden_schema = json.load(f)

    golden_schema = None

    return {
        'config': config,
        'db_path': db_path,
        'test': test,
        'schemas': schemas,
        'generation_model': generation_model,
        'effort': config.get('PARAMETERS', 'effort', fallback='low'),
        'few_shot_manager': few_shot_manager,
        'golden_schema': golden_schema
    }


# Pydantic models
class ColumnConnection(BaseModel):
    input_words: str
    related_column: str
    rationale: str

class SQLResponse(BaseModel):
    cols_io_connection: List[ColumnConnection]
    full_sql_query: str

# Initialize OpenAI client
import anthropic
client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ.get("OPENROUTER_API_KEY"))
anthropic_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

async def oai_call(system_prompt, user_prompt, model, temp=0.001, effort='low'):
    try:
        if model in ['gpt-4o', 'gpt-4o-mini', 'gpt-4.1', 'gpt-4.1-mini', 'gpt-4.1-nano']:
            response = await client.responses.parse(
                model=model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                text_format=SQLResponse,
                temperature=temp,
            )
            out = json.loads(response.output_parsed.model_dump_json(indent=2))
        elif model in ['gpt-5', 'gpt-5-mini', 'gpt-5-nano']:
            response = await client.responses.parse(
                model=model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                reasoning={ "effort": effort, 'summary': 'detailed'},
                text_format=SQLResponse
            )
            out = json.loads(response.output_parsed.model_dump_json(indent=2))
        elif model in ['o3', 'o3-mini', 'o3-mini-high','o4-mini', 'o4-mini-high']:
            response = await client.responses.parse(
                model=model,  # reasoning model
                reasoning={"effort": effort, 'summary': 'detailed'},  # controls reasoning depth: "low" | "medium" | "high"
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                text_format=SQLResponse
            )
            out = json.loads(response.output_parsed.model_dump_json(indent=2))
        elif model in ['claude-sonnet-4-20250514', 'claude-opus-4-20250514', 'claude-sonnet-4-5', 'claude-haiku-4-5']:

            thinking_budgets = {'low': 1024, 'medium': 2048, 'high': 4096}

            params = {
                "model": model,
                "max_tokens": 8000,
                "system": system_prompt,
                "messages": [{"role": "user", "content": [{"type": "text", "text": user_prompt}]}]
            }

            if effort in thinking_budgets:
                params["thinking"] = {"type": "enabled", "budget_tokens": thinking_budgets[effort], "generate_summary": True}

            response = anthropic_client.messages.create(**params)

            # Parse using structured output approach
            response_data = await client.responses.parse(
                model="gpt-4o",  # Use GPT model for structured parsing
                input=[
                    {"role": "system", "content": "Parse the following response into structured JSON format"},
                    {"role": "user", "content": response.content[-1].text}
                ],
                text_format=SQLResponse
            )
            out = json.loads(response_data.output_parsed.model_dump_json(indent=2))
        elif model in ['ft:gpt-4o-2024-05-13:distyl-ai::9lA8FJcU']:
            n = 1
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
        else:
            raise ValueError(f"Model {model} not supported. Only supported models are: gpt-4o, gpt-4o-mini, gpt-4.1, gpt-4.1-mini, gpt-4.1-nano, gpt-5, gpt-5-mini, gpt-5-nano, o3, o3-mini, o4-mini, o4-mini-high")
    except Exception as e:
        return {"cols_io_connection": [], "full_sql_query": str(e)}, str(e)
    try:
        raw_response_json = response.model_dump_json(indent=2)
    except:
        raw_response_json = str(response)

    return out, raw_response_json


async def generate_sql_query(input_query, evidence, schema, model, temp=0.001, effort='low', few_shot=""):
    """Generate SQL query using Jinja2 template for cleaner prompt management."""

    # Load and render the template
    template_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'prompts', 'sql_generation.jinja2')
    with open(template_path, 'r') as f:
        template_content = f.read()

    template = Template(template_content)
    SYSTEM_PROMPT = template.render(
        schema=schema,
        few_shot_examples=few_shot.strip() if few_shot.strip() else None
    )

    USER_PROMPT = f"""### OUTPUT

### INPUT QUERY
{input_query}

### Evidence
{evidence}
<OUTPUT>: """

    result, raw_response = await oai_call(SYSTEM_PROMPT, USER_PROMPT, model=model, temp=temp, effort=effort)
    return result, SYSTEM_PROMPT, USER_PROMPT, raw_response

async def process_single_query(index, item, schemas, generation_model, db_path, effort, run_timestamp=None, few_shot_n=0, golden_schema=None):
    """Process a single query - async worker function."""
    start_time = time.time()
    TEMP = 0.001  # Keep hardcoded for now as requested

    query_index = index
    question_id = item['question_id']
    question = item['question']
    evidence = item['evidence']
    ground_truth_query = item['SQL']
    query_db_id = item['db_id']
    difficulty = item.get('difficulty', 'unknown')
    query_db_path = f"{db_path}{query_db_id}/{query_db_id}.sqlite"
    if golden_schema:
        query_db_schema = golden_schema[str(question_id)] # schemas[query_db_id][2]
    else:
        # print("################################ Golden schema not found")
        query_db_schema = schemas[query_db_id][2]
    # Initialize logger if run_timestamp is provided
    logger = None
    if run_timestamp:
        try:
            logger = create_query_logger(query_index, run_timestamp)
            logger.log_query_info(question, evidence, query_db_id, difficulty, ground_truth_query, question_id)
        except Exception as e:
            print(f"Failed to initialize logger for query {query_index}: {e}")

    # Get few-shot examples (initialize manager per worker process)
    few_shot_examples = ""
    if few_shot_n > 0:
        train_data_path = "/Users/dsaluru/Desktop/BIRD/data/input/train/train_with_embeddings.json"
        try:
            few_shot_manager = FewShotExampleManager(train_data_path, few_shot_n)
            few_shot_examples = few_shot_manager.get_examples(question)
        except Exception as e:
            print(f"Failed to get few-shot examples for query {query_index}: {e}")
            few_shot_examples = ""

    # Generate SQL
    generation_start = time.time()
    result, system_prompt, user_prompt, raw_response = await generate_sql_query(
        input_query=question,
        evidence=evidence,
        schema=query_db_schema,
        model=generation_model,
        temp=TEMP,
        effort=effort,
        few_shot=few_shot_examples
    )
    generation_duration = (time.time() - generation_start) * 1000

    if generation_model == 'ft:gpt-4o-2024-05-13:distyl-ai::9lA8FJcU':
        generated_sql_query = flexibly_parse_json(result)
        generated_cols_io_connection = []
    else:
        generated_sql_query = result['full_sql_query']
        generated_cols_io_connection = result['cols_io_connection']

    # Log generation stage
    if logger:
        try:
            logger.log_generation(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                candidates=[str(generated_sql_query)],  # Single candidate for single-shot
                selected_sql=str(generated_sql_query),
                duration_ms=generation_duration,
                raw_response_json=raw_response
            )
        except Exception as e:
            print(f"Failed to log generation for query {query_index}: {e}")

    # Log final result and finalize
    if logger:
        try:
            total_duration = (time.time() - start_time) * 1000
            # Simple execution preview - just indicate if it's an Exception or valid SQL
            execution_success = not isinstance(generated_sql_query, Exception)
            result_preview = "Exception occurred" if not execution_success else "SQL query generated"
            error_message = str(generated_sql_query) if not execution_success else ""
            
            logger.log_final_result(
                final_sql=str(generated_sql_query),
                execution_success=execution_success,
                result_preview=result_preview,
                error_message=error_message
            )
            logger.finalize(status="success" if execution_success else "error", total_duration_ms=total_duration)
        except Exception as e:
            print(f"Failed to finalize logger for query {query_index}: {e}")

    return {
        'query_index': query_index,
        'question_id': question_id,
        'question': question,
        'evidence': evidence,
        'generated_sql_query': generated_sql_query,
        'generated_cols_io_connection': generated_cols_io_connection,
        'ground_truth_query': ground_truth_query,
        'query_db_id': query_db_id,
        'query_db_path': query_db_path,
        'query_db_schema': query_db_schema,
    }

async def main(config_file=None):
    """Main execution function."""
    # Get config file path
    config_path = get_config_path(config_file)

    # Load configuration and data
    data = load_config_and_data(config_path)
    test = data['test']
    schemas = data['schemas']
    db_path = data['db_path']
    few_shot_manager = data['few_shot_manager']
    golden_schema = data['golden_schema']
    # Experiment parameters from config
    MODEL = data['generation_model']
    EFFORT = data['effort']

    all_results = []
    # Process each query asynchronously
    tasks = [
        process_single_query(i, item, schemas, MODEL, db_path, EFFORT, few_shot_n=few_shot_manager.few_shot_n, golden_schema=golden_schema)
        for i, item in enumerate(test)
    ]
    all_results = await asyncio.gather(*tasks)

    return all_results


if __name__ == "__main__":
    results = asyncio.run(main())
    print(f"Processed {len(results)} queries successfully.")