import asyncio
import numpy as np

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
                    # Determine return format based on what we can infer from the function
                    # For runner.py (process_query): 11 args, has backup_generation_model at index 4
                    # For runner_single.py (process_single_query): 9 args, no backup_generation_model
                    # We'll check the length to distinguish
                    if len(args) == 9:
                        # This looks like runner_single.py format (process_single_query)
                        # Args: (index, item, schemas, generation_model, db_path, effort, run_timestamp, few_shot_n, golden_schema)
                        item = args[1]
                        return {
                            'query_index': query_index,
                            'question_id': item.get('question_id', None),
                            'question': item.get('question', ''),
                            'evidence': item.get('evidence', ''),
                            'generated_sql_query': Exception(f"Query timeout after {query_timeout}s"),
                            'generated_cols_io_connection': [],
                            'ground_truth_query': item.get('SQL', ''),
                            'query_db_id': item.get('db_id', 'unknown'),
                        }
                    else:
                        # This looks like runner.py format (process_query)
                        # Args: (index, item, schemas, generation_model, backup_generation_model, correction_model, estimation_model, db_path, run_timestamp, few_shot_n, effort)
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

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def search(query_embedding, embeddings_array, top_k=4):
    # Compute similarities
    sims = np.dot(embeddings_array, query_embedding) / (
        np.linalg.norm(embeddings_array, axis=1) * np.linalg.norm(query_embedding)
    )
    
    # Get top-k indices (sorted by similarity, descending)
    top_indices = np.argsort(sims)[::-1][:top_k]
    return top_indices, sims[top_indices]