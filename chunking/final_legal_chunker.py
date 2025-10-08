import os
import re
import json
from typing import List, Dict, Any
from pathlib import Path
import hashlib

class FinalLegalChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.judge_metadata_map = {}
    
    def load_judge_metadata(self, judge_extraction_file: str = "clean_judge_extraction.json"):
        """Load pre-extracted judge metadata from JSON file"""
        if os.path.exists(judge_extraction_file):
            with open(judge_extraction_file, 'r', encoding='utf-8') as f:
                judge_data = json.load(f)
                self.judge_metadata_map = judge_data.get('case_details', {})
            print(f"✅ Loaded judge metadata for {len(self.judge_metadata_map)} cases")
        else:
            print(f"❌ Judge extraction file not found: {judge_extraction_file}")
            self.judge_metadata_map = {}
    
    def get_judge_for_file(self, filename: str) -> str:
        """Get clean judge name from pre-extracted metadata"""
        file_data = self.judge_metadata_map.get(filename, {})
        judges = file_data.get('judges', [])
        
        if judges:
            # Return the first judge (main judge)
            main_judge = judges[0]
            # Clean up any remaining duplicates or formatting issues
            main_judge = re.sub(r',\s*[JC]\.\s*[JC]\.$', ', J.', main_judge)
            return main_judge
        else:
            return "Unknown Judge"
    
    def read_documents_from_folder(self, folder_path: str) -> Dict[str, str]:
        """Read all text files from a folder"""
        documents = {}
        folder = Path(folder_path)
        
        for file_path in folder.glob("*.txt"):
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    content = file.read()
                    documents[file_path.name] = content
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
                
        return documents
    
    def extract_comprehensive_metadata(self, filename: str, content: str) -> Dict[str, Any]:
        """Extract comprehensive legal metadata using reliable judge data"""
        metadata = {
            'filename': filename,
            'case_name': '',
            'court': '',
            'date': '',
            'citation': '',
            'judge': self.get_judge_for_file(filename),  # Use reliable judge data
            'verdict': '',
            'verdict_type': '',
            'legal_issues': [],
            'acts_sections': [],
            'disposition': '',
            'final_outcome': '',
            'case_summary': ''
        }
        
        lines = [line.strip() for line in content.split('\n') if line.strip()]
        
        # Extract case name (first meaningful line)
        if lines:
            metadata['case_name'] = lines[0]
        
        # Extract court
        for line in lines[:10]:
            if 'Supreme Court' in line:
                metadata['court'] = 'Supreme Court of India'
                break
            elif 'High Court' in line:
                metadata['court'] = line
                break
        
        # Extract date
        date_patterns = [
            r'\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}',
        ]
        
        for pattern in date_patterns:
            for line in lines[:10]:
                date_match = re.search(pattern, line)
                if date_match:
                    metadata['date'] = date_match.group()
                    break
            if metadata['date']:
                break
        
        # Extract citation
        citation_patterns = [
            r'(?:Writ Petition|Cr\.?A\.?|Civil Appeal|Appeal|Criminal Appeal|WP|CA|CrA)[\s\w]*No\.?\s*[\w\d\s\/\-]+',
        ]
        
        for pattern in citation_patterns:
            for line in lines[:10]:
                citation_match = re.search(pattern, line, re.IGNORECASE)
                if citation_match:
                    metadata['citation'] = citation_match.group().strip()
                    break
            if metadata['citation']:
                break
        
        # Extract verdict information
        verdict_info = self._extract_verdict_improved(content)
        metadata.update(verdict_info)
        
        # Extract other legal elements
        metadata['legal_issues'] = self._extract_legal_issues(content)
        metadata['acts_sections'] = self._extract_acts_sections(content)
        metadata['case_summary'] = self._extract_case_summary(content)
        
        return metadata
    
    def _extract_verdict_improved(self, content: str) -> Dict[str, str]:
        """Extract comprehensive verdict information"""
        verdict_info = {
            'explicit_verdict': '',
            'verdict': '',
            'verdict_type': 'unknown',
            'disposition': '',
            'final_outcome': ''
        }
        
        lines = [line.strip() for line in content.split('\n') if line.strip()]
        
        # Look in last 15 lines for verdict
        search_lines = lines[-15:] if len(lines) > 15 else lines
        
        verdict_patterns = [
            (r'appeal\s+(is\s+)?allowed', 'allowed', 'Appeal allowed'),
            (r'appeal\s+(is\s+)?dismissed', 'dismissed', 'Appeal dismissed'),
            (r'petition\s+(is\s+)?allowed', 'allowed', 'Petition allowed'),
            (r'petition\s+(is\s+)?dismissed', 'dismissed', 'Petition dismissed'),
            (r'conviction\s+(is\s+)?set\s+aside', 'allowed', 'Conviction set aside'),
            (r'acquitted', 'acquitted', 'Accused acquitted'),
            (r'convicted', 'convicted', 'Accused convicted'),
        ]
        
        for pattern, v_type, outcome in verdict_patterns:
            for line in search_lines:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    verdict_info['explicit_verdict'] = match.group(0)
                    verdict_info['verdict'] = outcome
                    verdict_info['verdict_type'] = v_type
                    verdict_info['final_outcome'] = outcome
                    verdict_info['disposition'] = outcome
                    break
            if verdict_info['verdict']:
                break
        
        return verdict_info
    
    def _extract_legal_issues(self, content: str) -> List[str]:
        """Extract legal issues"""
        issues = []
        issue_patterns = [
            r'whether[^\.\n]{10,300}\?',
            r'issue[^\.\n]{10,200}\?',
            r'question[^\.\n]{10,200}\?'
        ]
        
        for pattern in issue_patterns:
            matches = re.finditer(pattern, content, re.IGNORECASE)
            for match in matches:
                issue = match.group().strip()
                if 20 < len(issue) < 500:
                    issues.append(issue)
        
        return list(set(issues))[:3]  # Remove duplicates
    
    def _extract_acts_sections(self, content: str) -> List[str]:
        """Extract acts and sections"""
        acts_sections = []
        
        # Pattern for sections with acts
        section_pattern = r'Section\s+\d+[A-Z]*\s+of\s+the\s+[A-Za-z\s]+(?:Act|Code)'
        matches = re.finditer(section_pattern, content, re.IGNORECASE)
        
        for match in matches:
            act_section = match.group().strip()
            if act_section not in acts_sections:
                acts_sections.append(act_section)
        
        # Pattern for standalone acts
        act_pattern = r'[A-Za-z\s]+Act,\s+\d{4}'
        act_matches = re.finditer(act_pattern, content, re.IGNORECASE)
        
        for match in act_matches:
            act = match.group().strip()
            if act not in acts_sections:
                acts_sections.append(act)
        
        return acts_sections[:8]
    
    def _extract_case_summary(self, content: str) -> str:
        """Extract case summary from first paragraphs"""
        lines = content.split('\n')
        summary_lines = []
        
        for line in lines:
            line = line.strip()
            if line and len(line) > 20 and not line.startswith(('Supreme Court', 'High Court')):
                summary_lines.append(line)
                if len(' '.join(summary_lines).split()) > 150:  # ~150 words
                    break
                if len(summary_lines) >= 5:
                    break
        
        summary = ' '.join(summary_lines)
        return summary[:500] + '...' if len(summary) > 500 else summary
    
    def create_verdict_chunk(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Create verdict summary chunk in EXACT requested format"""
        
        content = f"""CASE: {metadata['case_name']}
COURT: {metadata['court']}
DATE: {metadata['date']}
CITATION: {metadata['citation']}
JUDGE: {metadata['judge']}

VERDICT & OUTCOME:
- Explicit Verdict: {metadata['explicit_verdict']}
- Verdict Type: {metadata['verdict_type'].upper()}
- Final Outcome: {metadata['final_outcome']}

CASE SUMMARY:
{metadata['case_summary']}

RELEVANT ACTS & SECTIONS:
{chr(10).join(f'- {section}' for section in metadata['acts_sections'])}"""
        
        chunk_id = hashlib.md5(content.encode()).hexdigest()[:16]
        
        return {
            'chunk_id': f"{metadata['filename']}_verdict",
            'content': content,
            'metadata': {
                'filename': metadata['filename'],
                'case_name': metadata['case_name'],
                'court': metadata['court'],
                'date': metadata['date'],
                'citation': metadata['citation'],
                'judge': metadata['judge'],  # Single judge name
                'verdict': metadata['explicit_verdict'],
                'verdict_type': metadata['verdict_type'],
                'legal_issues': metadata['legal_issues'],
                'acts_sections': metadata['acts_sections'],
                'disposition': metadata['disposition'],
                'final_outcome': metadata['final_outcome'],
                'case_summary': metadata['case_summary'],
                'chunk_type': 'verdict_summary',
                'is_verdict_chunk': True,
                'chunk_index': 0,
                'word_count': len(content.split())
            }
        }
    
    def preprocess_document(self, content: str) -> List[str]:
        """Split document into sections"""
        sections = re.split(r'\n\s*\n', content.strip())
        return [s.strip() for s in sections if s.strip() and len(s.strip()) > 10]
    
    def smart_chunking(self, sections: List[str], base_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create content chunks from sections"""
        chunks = []
        
        for i, section in enumerate(sections):
            words = section.split()
            
            if len(words) <= self.chunk_size:
                chunk_data = {
                    'chunk_id': f"{base_metadata['filename']}_content_{i+1}",
                    'content': section,
                    'metadata': {
                        **{k: v for k, v in base_metadata.items() if k != 'filename'},
                        'filename': base_metadata['filename'],
                        'section_index': i,
                        'chunk_index': len(chunks) + 1,
                        'chunk_type': 'content',
                        'word_count': len(words),
                        'is_verdict_chunk': False
                    }
                }
                chunks.append(chunk_data)
            else:
                # Split large section
                words = section.split()
                for j in range(0, len(words), self.chunk_size - self.chunk_overlap):
                    chunk_words = words[j:j + self.chunk_size]
                    chunk_content = ' '.join(chunk_words)
                    
                    chunk_data = {
                        'chunk_id': f"{base_metadata['filename']}_content_{i+1}_{j//self.chunk_size + 1}",
                        'content': chunk_content,
                        'metadata': {
                            **{k: v for k, v in base_metadata.items() if k != 'filename'},
                            'filename': base_metadata['filename'],
                            'section_index': i,
                            'chunk_index': len(chunks) + 1,
                            'chunk_type': 'content_part',
                            'word_count': len(chunk_words),
                            'is_verdict_chunk': False
                        }
                    }
                    chunks.append(chunk_data)
                    
                    if j + self.chunk_size >= len(words):
                        break
        
        return chunks
    
    def chunk_documents(self, folder_path: str) -> List[Dict[str, Any]]:
        """Main chunking method"""
        # Load reliable judge data first
        self.load_judge_metadata()
        
        documents = self.read_documents_from_folder(folder_path)
        all_chunks = []
        
        print(f"📂 Processing {len(documents)} cases...")
        
        for filename, content in documents.items():
            # Extract metadata using reliable judge data
            metadata = self.extract_comprehensive_metadata(filename, content)
            
            # Create verdict chunk (in your exact format)
            verdict_chunk = self.create_verdict_chunk(metadata)
            all_chunks.append(verdict_chunk)
            
            # Create content chunks
            sections = self.preprocess_document(content)
            content_chunks = self.smart_chunking(sections, metadata)
            all_chunks.extend(content_chunks)
            
            # Progress indicator
            if len(all_chunks) % 100 == 0:
                print(f"Created {len(all_chunks)} chunks...")
        
        return all_chunks
    
    def save_chunks(self, chunks: List[Dict[str, Any]], output_file: str):
        """Save chunks to JSON"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved {len(chunks)} chunks to {output_file}")
        
        # Also save flat chunks for easier use
        flat_output = output_file.replace('.json', '_flat.json')
        with open(flat_output, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved flat chunks to {flat_output}")

def main():
    chunker = FinalLegalChunker()
    
    folder_path = "Object_casedocs"
    if not os.path.exists(folder_path):
        print(f"❌ Folder '{folder_path}' not found")
        return
    
    chunks = chunker.chunk_documents(folder_path)
    chunker.save_chunks(chunks, "legal_chunks_final.json")
    
    # Show samples
    verdict_chunks = [c for c in chunks if c['metadata']['is_verdict_chunk']]
    print(f"\n📊 SUMMARY:")
    print(f"Total chunks: {len(chunks)}")
    print(f"Verdict chunks: {len(verdict_chunks)}")
    print(f"Content chunks: {len(chunks) - len(verdict_chunks)}")
    
    print(f"\n🎯 SAMPLE VERDICT CHUNKS:")
    for i, chunk in enumerate(verdict_chunks[:2]):
        print(f"\n{'='*50}")
        print(f"SAMPLE {i+1}:")
        print(f"{'='*50}")
        print(f"Case: {chunk['metadata']['case_name']}")
        print(f"Judge: {chunk['metadata']['judge']}")
        print(f"Verdict: {chunk['metadata']['verdict']}")
        print(f"Format check: {chunk['chunk_id']} - {len(chunk['content'])} chars")
        print(f"\nContent preview:")
        print(chunk['content'][:300] + "..." if len(chunk['content']) > 300 else chunk['content'])

if __name__ == "__main__":
    main()