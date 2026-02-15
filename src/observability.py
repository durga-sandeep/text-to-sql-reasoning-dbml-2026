import json
import os
import time
from datetime import datetime
from threading import Lock
from typing import Any, Dict, Optional
import pandas as pd


class QueryLogger:
    """Thread-safe logger for individual query execution tracking."""
    
    def __init__(self, query_idx: int, run_id: str, log_dir: str):
        self.query_idx = query_idx
        self.run_id = run_id
        self.log_dir = log_dir
        self.query_file = os.path.join(log_dir, f"query_{query_idx:03d}.json")
        self._lock = Lock()
        
        # Initialize log structure
        self.log_data = {
            "query_index": query_idx,  # Array index (0, 1, 2...)
            "question_id": None,       # Actual question_id from JSON (5, 10, 15...)
            "run_id": run_id,
            "timestamp_start": datetime.now().isoformat(),
            "natural_query": "",
            "evidence": "",
            "db_id": "",
            "difficulty": "",
            "ground_truth_sql": "",
            "stages": {
                "estimation": {
                    "attempts": [],
                    "final": None,
                    "duration_ms": 0
                },
                "generation": {
                    "system_prompt": "",
                    "user_prompt": "",
                    "candidates": [],
                    "selected_sql": "",
                    "duration_ms": 0
                },
                "corrections": [],
                "final_result": {
                    "sql": "",
                    "execution_success": False,
                    "result_preview": "",
                    "error_message": "",
                    "accuracy": {
                        "is_correct": None,
                        "ground_truth_executable": None,
                        "evaluation_error": "",
                        "timestamp": ""
                    }
                }
            },
            "timings": {
                "total_ms": 0,
                "estimation_ms": 0,
                "generation_ms": 0,
                "correction_ms": 0
            },
            "status": "started",
            "timestamp_end": ""
        }
        
        # Ensure directory exists
        os.makedirs(log_dir, exist_ok=True)
    
    def log_query_info(self, question: str, evidence: str, db_id: str, difficulty: str, ground_truth_sql: str, question_id: int = None):
        """Log basic query information."""
        with self._lock:
            self.log_data["natural_query"] = question
            self.log_data["evidence"] = evidence
            self.log_data["db_id"] = db_id
            self.log_data["difficulty"] = difficulty
            self.log_data["ground_truth_sql"] = ground_truth_sql
            if question_id is not None:
                self.log_data["question_id"] = question_id
    
    def log_estimation_attempt(self, attempt_data: Dict[str, Any]):
        """Log a single estimation attempt."""
        with self._lock:
            self.log_data["stages"]["estimation"]["attempts"].append({
                "timestamp": datetime.now().isoformat(),
                "result": attempt_data
            })
    
    def log_estimation_final(self, final_estimate: Dict[str, Any], duration_ms: float, raw_response_json=None):
        """Log final estimation result."""
        with self._lock:
            self.log_data["stages"]["estimation"]["final"] = final_estimate
            self.log_data["stages"]["estimation"]["duration_ms"] = duration_ms
            if raw_response_json:
                self.log_data["stages"]["estimation"]["raw_llm_response"] = raw_response_json
            self.log_data["timings"]["estimation_ms"] = duration_ms
    
    def log_generation(self, system_prompt: str, user_prompt: str, candidates: list, selected_sql: str, duration_ms: float, raw_response_json=None):
        """Log SQL generation stage."""
        with self._lock:
            # Store full prompts without truncation
            self.log_data["stages"]["generation"]["system_prompt"] = system_prompt
            self.log_data["stages"]["generation"]["user_prompt"] = user_prompt
            self.log_data["stages"]["generation"]["candidates"] = candidates
            self.log_data["stages"]["generation"]["selected_sql"] = selected_sql
            self.log_data["stages"]["generation"]["duration_ms"] = duration_ms
            if raw_response_json:
                # Handle both single response and list of responses
                if isinstance(raw_response_json, list):
                    self.log_data["stages"]["generation"]["raw_llm_responses"] = raw_response_json
                else:
                    self.log_data["stages"]["generation"]["raw_llm_response"] = raw_response_json
            self.log_data["timings"]["generation_ms"] = duration_ms
    
    def log_initial_generation_accuracy(self, is_correct: bool, ground_truth_success: bool, error_message: str = ""):
        """Log accuracy evaluation for the initial generated SQL (before corrections)."""
        with self._lock:
            self.log_data["stages"]["generation"]["initial_accuracy"] = {
                "is_correct": is_correct,
                "ground_truth_executable": ground_truth_success,
                "evaluation_error": error_message,
                "timestamp": datetime.now().isoformat()
            }
    
    def log_correction_attempt(self, attempt_num: int, issue_type: str, original_sql: str, corrected_sql: str, success: bool, error_msg: str = "", raw_response_json=None):
        """Log a correction attempt."""
        correction_data = {
            "attempt": attempt_num,
            "timestamp": datetime.now().isoformat(),
            "issue_type": issue_type,
            "original_sql": original_sql,
            "corrected_sql": corrected_sql,
            "success": success,
            "error_message": error_msg
        }

        if raw_response_json:
            correction_data["raw_llm_response"] = raw_response_json

        with self._lock:
            self.log_data["stages"]["corrections"].append(correction_data)
    
    def log_stage_info(self, stage: str, message: str):
        """Log general stage information."""
        with self._lock:
            # Add to a general info list if not exists
            if "stage_info" not in self.log_data:
                self.log_data["stage_info"] = []

            self.log_data["stage_info"].append({
                "timestamp": datetime.now().isoformat(),
                "stage": stage,
                "message": message
            })
    
    def log_final_result(self, final_sql: str, execution_success: bool, result_preview: str, error_message: str = ""):
        """Log final execution result."""
        with self._lock:
            self.log_data["stages"]["final_result"]["sql"] = final_sql
            self.log_data["stages"]["final_result"]["execution_success"] = execution_success
            self.log_data["stages"]["final_result"]["result_preview"] = result_preview
            self.log_data["stages"]["final_result"]["error_message"] = error_message
    
    def log_accuracy(self, is_correct: bool, ground_truth_success: bool, error_message: str = ""):
        """Log query-level accuracy evaluation."""
        with self._lock:
            self.log_data["stages"]["final_result"]["accuracy"] = {
                "is_correct": is_correct,
                "ground_truth_executable": ground_truth_success,
                "evaluation_error": error_message,
                "timestamp": datetime.now().isoformat()
            }
    
    def finalize(self, status: str, total_duration_ms: float):
        """Finalize the log with final status and timing."""
        with self._lock:
            self.log_data["status"] = status
            self.log_data["timestamp_end"] = datetime.now().isoformat()
            self.log_data["timings"]["total_ms"] = total_duration_ms
            
            # Calculate correction time
            correction_time = sum(
                correction.get("duration_ms", 0) 
                for correction in self.log_data["stages"]["corrections"]
            )
            self.log_data["timings"]["correction_ms"] = correction_time
            
            self._save_log()
    
    def _save_log(self):
        """Thread-safe save to JSON file."""
        try:
            with open(self.query_file, 'w') as f:
                json.dump(self.log_data, f, indent=2)
        except Exception as e:
            # Fallback - at least print the error
            print(f"Failed to save log for query {self.query_idx}: {str(e)}", flush=True)


class RunLogger:
    """Manages the overall run and creates individual query loggers."""
    
    def __init__(self, base_log_dir: str = "logs"):
        self.run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_dir = os.path.join(base_log_dir, f"run_{self.run_id}")
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Save run configuration
        self.config_file = os.path.join(self.log_dir, "config_snapshot.json")
        self._save_config_snapshot()
    
    def create_query_logger(self, query_idx: int) -> QueryLogger:
        """Create a new query logger for a specific query."""
        return QueryLogger(query_idx, self.run_id, self.log_dir)
    
    def _save_config_snapshot(self):
        """Save current configuration snapshot."""
        config_data = {
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(),
            "log_directory": self.log_dir
        }
        
        # Try to read config.ini if it exists
        try:
            import configparser
            config = configparser.ConfigParser()
            config.read('config.ini')
            config_data["config_ini"] = {section: dict(config.items(section)) for section in config.sections()}
        except Exception:
            config_data["config_ini"] = "Could not read config.ini"
        
        try:
            with open(self.config_file, 'w') as f:
                json.dump(config_data, f, indent=2)
        except Exception as e:
            print(f"Failed to save config snapshot: {str(e)}", flush=True)


# Global run logger instance
_run_logger = None

def get_run_logger(base_log_dir: str = "logs") -> RunLogger:
    """Get or create the global run logger."""
    global _run_logger
    if _run_logger is None:
        _run_logger = RunLogger(base_log_dir)
    return _run_logger

def create_query_logger(query_idx: int, run_timestamp: str = None) -> QueryLogger:
    """Convenience function to create a query logger."""
    if run_timestamp is None:
        raise ValueError(f"run_timestamp is required for query {query_idx}. This indicates a problem with timestamp passing from runner.py")
    
    # Create logger with specific timestamp
    log_dir = os.path.join("logs", f"run_{run_timestamp}")
    return QueryLogger(query_idx, run_timestamp, log_dir)