import json
import os
import numpy as np
from openai import OpenAI
from src.utils import search


class FewShotExampleManager:
    """Manages few-shot examples for SQL generation using embedding-based retrieval."""
    
    def __init__(self, train_data_path, few_shot_n=0, embedding_model="text-embedding-3-small"):
        """Initialize the few-shot example manager.
        
        Args:
            train_data_path: Path to the training data JSON file with embeddings
            few_shot_n: Number of few-shot examples to retrieve (0 = disabled)
            embedding_model: OpenAI embedding model to use
        """
        self.few_shot_n = few_shot_n
        self.embedding_model = embedding_model
        self.train_data = None
        self.embeddings_array = None
        self.embedding_client = None
        
        # Only load training data if few-shot is enabled
        if few_shot_n > 0:
            self._load_training_data(train_data_path)
            self.embedding_client = OpenAI()
    
    def _load_training_data(self, train_data_path):
        """Load training data and cache embeddings array.
        
        Args:
            train_data_path: Path to the training data JSON file
            
        Raises:
            FileNotFoundError: If training data file doesn't exist
            ValueError: If training data is invalid
        """
        if not os.path.exists(train_data_path):
            raise FileNotFoundError(f"Few-shot training data not found at: {train_data_path}")
        
        try:
            with open(train_data_path, 'r') as f:
                self.train_data = json.load(f)
            
            # Extract embeddings and create numpy array
            embeddings = [x['embeddings'] for x in self.train_data]
            self.embeddings_array = np.array(embeddings)
            
            # print(f"Loaded {len(self.train_data)} training examples for few-shot learning")
            
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            raise ValueError(f"Invalid training data format: {e}")
    
    def get_examples(self, question):
        """Get formatted few-shot examples for a given question.
        
        Args:
            question: The input question to find similar examples for
            
        Returns:
            str: Formatted few-shot examples string, empty if few_shot_n=0
        """
        # Return empty string if few-shot is disabled
        if self.few_shot_n == 0:
            return ""
        
        # Get embedding for the input question
        query_emb = self.embedding_client.embeddings.create(
            model=self.embedding_model,
            input=question
        ).data[0].embedding
        query_emb = np.array(query_emb)
        
        # Find top-k similar examples
        top_idx, top_scores = search(query_emb, self.embeddings_array, top_k=self.few_shot_n)
        
        # Format examples
        few_shot_examples = ""
        for count, idx in enumerate(top_idx):
            few_shot_examples += f"Gold Example {count + 1}:\n"
            few_shot_examples += f"question: {self.train_data[idx]['question']}\n"
            few_shot_examples += f"Gold SQL: {self.train_data[idx]['SQL']}\n\n"
        
        return few_shot_examples
    
    def is_enabled(self):
        """Check if few-shot examples are enabled.
        
        Returns:
            bool: True if few-shot is enabled, False otherwise
        """
        return self.few_shot_n > 0