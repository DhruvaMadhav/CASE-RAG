# evaluation/create_ground_truth.py
import json
import random
import re
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add evaluation directory to path for imports
EVAL_DIR = Path(__file__).parent
sys.path.append(str(EVAL_DIR))

# Manual config since we're running directly
BASE_DIR = EVAL_DIR.parent
CHUNKS_FILE = BASE_DIR / "legal_chunks_final_flat.json"
EVAL_QUERIES_FILE = EVAL_DIR / "evaluation_queries.json"
NUM_EVAL_QUERIES = 100
RANDOM_SEED = 42

class GroundTruthCreator:
    def __init__(self):
        self.chunks = []
        self.queries = []
    
    def load_chunks(self):
        """Load chunks from the main data directory"""
        if not CHUNKS_FILE.exists():
            raise FileNotFoundError(f"Chunks file not found: {CHUNKS_FILE}")
        
        with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
        print(f"✅ Loaded {len(self.chunks)} chunks from {CHUNKS_FILE}")
    
    def create_diverse_queries(self) -> List[Dict[str, Any]]:
        """Create evaluation queries WITHOUT judge-specific ones"""
        random.seed(RANDOM_SEED)
        
        # Get verdict chunks for meaningful queries
        verdict_chunks = [c for c in self.chunks if c['metadata'].get('is_verdict_chunk', False)]
        
        print(f"📊 Found {len(verdict_chunks)} verdict chunks")
        
        # Sample diverse cases
        sample_size = min(NUM_EVAL_QUERIES, len(verdict_chunks))
        sampled_chunks = random.sample(verdict_chunks, sample_size)
        
        evaluation_queries = []
        
        for chunk in sampled_chunks:
            metadata = chunk['metadata']
            
            # Create different query types
            query_types = [
                self._create_verdict_query(metadata, chunk['chunk_id']),
                self._create_legal_topic_query(metadata, chunk['chunk_id']),
                self._create_factual_query(metadata, chunk['chunk_id']),
                self._create_legal_issue_query(metadata, chunk['chunk_id'])
            ]
            
            evaluation_queries.extend(query_types)
        
        # Shuffle queries
        random.shuffle(evaluation_queries)
        
        return evaluation_queries
    
    def _create_verdict_query(self, metadata: Dict, chunk_id: str) -> Dict[str, Any]:
        """Create verdict-specific query"""
        return {
            'query': f"What was the verdict in {metadata['case_name']}?",
            'expected_chunk_id': chunk_id,
            'expected_case': metadata['case_name'],
            'query_type': 'verdict_specific',
            'difficulty': 'easy'
        }
    
    def _create_legal_topic_query(self, metadata: Dict, chunk_id: str) -> Dict[str, Any]:
        """Create legal topic query"""
        if metadata['acts_sections']:
            main_section = metadata['acts_sections'][0]
            query = f"Cases about {main_section}"
        else:
            case_name = metadata['case_name']
            if ' v ' in case_name:
                parties = case_name.split(' v ')[0]
                query = f"Legal cases involving {parties}"
            else:
                query = f"Legal principles in {metadata['case_name']}"
        
        return {
            'query': query,
            'expected_chunk_id': chunk_id,
            'expected_case': metadata['case_name'],
            'query_type': 'legal_topic',
            'difficulty': 'medium'
        }
    
    def _create_factual_query(self, metadata: Dict, chunk_id: str) -> Dict[str, Any]:
        """Create factual query about the case"""
        return {
            'query': f"Details about the case {metadata['case_name']}",
            'expected_chunk_id': chunk_id,
            'expected_case': metadata['case_name'],
            'query_type': 'factual',
            'difficulty': 'easy'
        }
    
    def _create_legal_issue_query(self, metadata: Dict, chunk_id: str) -> Dict[str, Any]:
        """Create legal issue-focused query"""
        if metadata['legal_issues']:
            issue = metadata['legal_issues'][0]
            issue = re.sub(r'^whether\s+', '', issue, flags=re.IGNORECASE)
            issue = re.sub(r'\s+', ' ', issue)
            issue = issue[:120] + '?' if len(issue) > 120 else issue
        else:
            if metadata['acts_sections']:
                issue = f"interpretation of {metadata['acts_sections'][0]}"
            else:
                issue = "legal principles involved in the case"
        
        return {
            'query': issue,
            'expected_chunk_id': chunk_id,
            'expected_case': metadata['case_name'],
            'query_type': 'legal_issue',
            'difficulty': 'hard'
        }
    
    def save_queries(self, queries: List[Dict[str, Any]]):
        """Save evaluation queries to file"""
        with open(EVAL_QUERIES_FILE, 'w', encoding='utf-8') as f:
            json.dump(queries, f, indent=2, ensure_ascii=False)
        print(f"💾 Saved {len(queries)} evaluation queries to {EVAL_QUERIES_FILE}")
    
    def create_ground_truth_dataset(self):
        """Main method to create ground truth dataset"""
        print("📝 CREATING GROUND TRUTH DATASET")
        print("=" * 50)
        
        self.load_chunks()
        queries = self.create_diverse_queries()
        self.save_queries(queries)
        
        # Print statistics
        query_types = {}
        difficulties = {}
        for query in queries:
            q_type = query['query_type']
            difficulty = query['difficulty']
            query_types[q_type] = query_types.get(q_type, 0) + 1
            difficulties[difficulty] = difficulties.get(difficulty, 0) + 1
        
        print("\n📊 Dataset Statistics:")
        print("   Query Types:")
        for q_type, count in query_types.items():
            print(f"     - {q_type}: {count} queries")
        
        print("   Difficulty Levels:")
        for difficulty, count in difficulties.items():
            print(f"     - {difficulty}: {count} queries")
        
        return queries

def main():
    creator = GroundTruthCreator()
    queries = creator.create_ground_truth_dataset()
    return queries

if __name__ == "__main__":
    main()