import os
import re
import json
from typing import List, Tuple, Dict, Any
from pathlib import Path

class CleanJudgeExtractor:
    def __init__(self):
        self.missing_judges_cases = []
        
        # Common false positives to exclude
        self.false_positives = {
            'the high court', 'this court', 'the court', 'court', 
            'bench', 'division bench', 'full bench', 'single bench',
            'learned judge', 'honourable court', 'hon ble court'
        }
    
    def extract_judges_clean_final(self, content: str, filename: str, case_name: str = "", citation: str = "") -> Tuple[List[str], bool]:
        """
        Final clean judge extraction with improved patterns
        """
        judges = []
        lines = [line.strip() for line in content.split('\n') if line.strip()]
        
        # Check only first 15 non-empty lines
        header_lines = lines[:15]
        header_section = '\n'.join(header_lines)
        
        # IMPROVED patterns - added missing formats
        patterns = [
            (r'[Bb]efore\s*:?\s*([^\.\n]{5,80})', 'before'),
            (r'[Bb]ench\s*:?\s*([^\.\n]{5,80})', 'bench_composition'),
            (r'([A-Z][a-zA-Z\s]+,\s*[JC]\.)', 'judge_comma_format'),  # NEW: "Grover, J." format
            (r'([A-Z][a-zA-Z]+\s+[JC]\.)', 'judge_space_format'),     # NEW: "Bhargava J." format  
            (r'([A-Z]\.\s*(?:[A-Z]\.\s*)*[A-Z][a-z]+,\s*[JC]\.)', 'judge_abbrev'),
            (r'[Tt]he\s+[Jj]udgment\s+was\s+delivered\s+by\s*:?\s*([^\.\n]{5,80})', 'standard_delivery'),
            (r'[Hh]on\'?ble\s+(?:Mr\.?|Ms\.?|Dr\.?|Justice\s+)?([^\.\n]{5,80})', 'honorable'),
            (r'[Dd]elivered\s+by\s*:?\s*([^\.\n]{5,80})', 'delivered_by'),  # NEW: Shorter pattern
        ]
        
        for pattern, pattern_name in patterns:
            matches = re.finditer(pattern, header_section)
            for match in matches:
                judge_text = match.group(1) if match.groups() else match.group()
                judge_text = judge_text.strip()
                
                if self._is_valid_judge_improved(judge_text):  # Use improved validation
                    clean_judge = self._clean_judge_name_properly(judge_text)
                    if clean_judge and clean_judge not in judges:
                        judges.append(clean_judge)
        
        # Final validation
        judges = [judge for judge in judges if self._is_real_judge_improved(judge)]
        
        found_judge = len(judges) > 0
        if not found_judge:
            self._track_missing_judge(filename, case_name, citation, header_lines)
        
        return judges, found_judge

    def _is_valid_judge_improved(self, text: str) -> bool:
        """Improved validation for judge names"""
        if len(text) < 3 or len(text) > 80:  # Reduced min length
            return False
        
        text_lower = text.lower()
        
        # Exclude false positives
        if any(fp in text_lower for fp in self.false_positives):
            return False
        
        # IMPROVED: More flexible name patterns
        name_patterns = [
            r'[A-Z][a-z]+',  # Single capital word
            r'[A-Z][a-z]+\s+[A-Z][a-z]+',  # Two words
            r'[A-Z]\.\s*[A-Z]',  # Initials
            r'[A-Z][A-Z]+',  # All caps single word
        ]
        
        # Check if any name pattern matches
        if not any(re.search(pattern, text) for pattern in name_patterns):
            return False
        
        # Exclude common non-judge phrases
        non_judge_phrases = [
            'division bench', 'full bench', 'single judge', 
            'learned', 'honourable', 'presiding officer', 'order of the court'
        ]
        if any(phrase in text_lower for phrase in non_judge_phrases):
            return False
        
        return True

    def _is_real_judge_improved(self, judge_name: str) -> bool:
        """Final check - more flexible"""
        judge_lower = judge_name.lower()
        
        # Exclude if it contains court references
        if any(court_word in judge_lower for court_word in ['court', 'bench']):
            return False
        
        # Should not be generic terms
        generic_terms = ['this', 'the', 'that', 'these', 'those', 'order', 'was', 'as', 'follows']
        words = judge_name.split()
        if any(word.lower() in generic_terms for word in words[:2]):
            return False
        
        return True
    
    def _clean_judge_name_properly(self, judge_text: str) -> str:
        """Proper cleaning without duplication"""
        cleaned = re.sub(r'\s+', ' ', judge_text.strip())
        
        # Remove honorifics and prefixes
        cleaned = re.sub(r'^(?:Hon\'ble|Honourable|Justice|Mr\.?|Ms\.?|Dr\.?|Shri|Smt\.?)\s+', '', cleaned, flags=re.IGNORECASE)
        
        # Remove content after certain markers
        cleaned = re.sub(r'\s*(?:and|&|\+).*$', '', cleaned)
        
        # Ensure proper judge designation (avoid duplication)
        if re.search(r',\s*[JC]\.$', cleaned):
            # Already has designation, ensure it's proper
            cleaned = re.sub(r',\s*[JC]\.\s*[JC]\.$', ', J.', cleaned)  # Remove duplicates
        else:
            # Add designation if missing
            if 'chief justice' in cleaned.lower() or ' cj' in cleaned.lower():
                cleaned = re.sub(r',?\s*chief justice', ', CJ.', cleaned, flags=re.IGNORECASE)
            else:
                cleaned += ', J.'
        
        return cleaned
    
    def _track_missing_judge(self, filename: str, case_name: str, citation: str, header_lines: List[str]):
        """Track cases where no judge was found"""
        case_info = {
            'filename': filename,
            'case_name': case_name,
            'citation': citation,
            'header_preview': header_lines[:5]
        }
        self.missing_judges_cases.append(case_info)
    
    def process_all_cases_clean(self, folder_path: str) -> Dict[str, Any]:
        """Process all cases with clean extraction"""
        documents = self.read_documents_from_folder(folder_path)
        results = {
            'total_cases': len(documents),
            'cases_with_judges': 0,
            'cases_without_judges': 0,
            'all_judges': [],
            'cases_by_judge': {},
            'case_details': {},
            'false_positives_removed': 0
        }
        
        print(f"🧹 PROCESSING {len(documents)} CASES WITH CLEAN EXTRACTION...")
        print("=" * 60)
        
        false_positive_count = 0
        
        for filename, content in documents.items():
            # Extract basic metadata
            metadata = self.extract_basic_metadata(filename, content)
            
            # Extract judges with clean method
            judges, found_judge = self.extract_judges_clean_final(
                content, filename, metadata['case_name'], metadata['citation']
            )
            
            # Count if we removed false positives (had judges before but not now)
            if not found_judge:
                # Check if this would have had false positives in previous run
                temp_judges, _ = self._extract_without_validation(content)
                if temp_judges:
                    false_positive_count += 1
            
            # Store case details
            results['case_details'][filename] = {
                'case_name': metadata['case_name'],
                'citation': metadata['citation'],
                'judges': judges,
                'judge_found': found_judge
            }
            
            if found_judge:
                results['cases_with_judges'] += 1
                
                # Track all unique judges
                for judge in judges:
                    if judge not in results['all_judges']:
                        results['all_judges'].append(judge)
                    
                    # Organize cases by judge
                    if judge not in results['cases_by_judge']:
                        results['cases_by_judge'][judge] = []
                    results['cases_by_judge'][judge].append({
                        'filename': filename,
                        'case_name': metadata['case_name'],
                        'citation': metadata['citation']
                    })
            else:
                results['cases_without_judges'] += 1
        
        results['false_positives_removed'] = false_positive_count
        return results
    
    def _extract_without_validation(self, content: str) -> Tuple[List[str], bool]:
        """Extract without validation to compare false positives"""
        judges = []
        lines = [line.strip() for line in content.split('\n') if line.strip()]
        header_section = '\n'.join(lines[:15])
        
        patterns = [
            r'[Bb]efore\s*:?\s*([^\.\n]+)',
            r'[Bb]ench\s*:?\s*([^\.\n]{10,100})',
            r'([A-Z]\.\s*(?:[A-Z]\.\s*)*[A-Z][a-z]+,\s*[JC]\.)',
            r'[Tt]he\s+[Jj]udgment\s+was\s+delivered\s+by\s*:?\s*([^\.\n]+)',
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, header_section)
            for match in matches:
                judge_text = match.group(1) if match.groups() else match.group()
                judges.append(judge_text.strip())
        
        return list(set(judges)), len(judges) > 0
    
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
    
    def extract_basic_metadata(self, filename: str, content: str) -> Dict[str, str]:
        """Extract basic case metadata"""
        metadata = {
            'filename': filename,
            'case_name': '',
            'citation': ''
        }
        
        lines = [line.strip() for line in content.split('\n') if line.strip()]
        
        if lines:
            metadata['case_name'] = lines[0]
        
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
        
        return metadata
    
    def print_clean_summary(self, results: Dict[str, Any]):
        """Print clean summary report"""
        print(f"\n📊 CLEAN JUDGE EXTRACTION SUMMARY")
        print("=" * 50)
        print(f"Total cases processed: {results['total_cases']}")
        print(f"Cases with valid judges: {results['cases_with_judges']}")
        print(f"Cases without judges: {results['cases_without_judges']}")
        print(f"False positives removed: {results['false_positives_removed']}")
        print(f"Unique real judges found: {len(results['all_judges'])}")
        
        # Show top real judges by case count
        print(f"\n🏆 TOP 10 REAL JUDGES BY CASE COUNT:")
        print("-" * 40)
        judge_counts = {}
        for judge, cases in results['cases_by_judge'].items():
            judge_counts[judge] = len(cases)
        
        # Filter out any remaining false positives in the top list
        real_judges = {j: c for j, c in judge_counts.items() 
                      if self._is_real_judge_improved(j) and not any(fp in j.lower() for fp in self.false_positives)}
        
        for i, (judge, count) in enumerate(sorted(real_judges.items(), key=lambda x: x[1], reverse=True)[:10], 1):
            print(f"{i:2d}. {judge}: {count} cases")
        
        # Show what we filtered out
        false_positives_in_top = {j: c for j, c in judge_counts.items() 
                                if not self._is_real_judge_improved(j) or any(fp in j.lower() for fp in self.false_positives)}
        
        if false_positives_in_top:
            print(f"\n🚫 FILTERED OUT (False Positives):")
            print("-" * 40)
            for judge, count in sorted(false_positives_in_top.items(), key=lambda x: x[1], reverse=True)[:5]:
                print(f"   {judge}: {count} cases")

def main_clean():
    extractor = CleanJudgeExtractor()
    
    folder_path = "Object_casedocs"
    
    if not os.path.exists(folder_path):
        print(f"❌ Error: Folder '{folder_path}' does not exist.")
        return
    
    # Process all cases with clean extraction
    results = extractor.process_all_cases_clean(folder_path)
    
    # Print clean summary
    extractor.print_clean_summary(results)
    
    # Save clean results
    with open("clean_judge_extraction.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Clean results saved to: clean_judge_extraction.json")
    
    if extractor.missing_judges_cases:
        print(f"\n📋 {len(extractor.missing_judges_cases)} cases need manual review")
        # Save missing cases for manual review
        with open("cases_needing_manual_review.json", 'w', encoding='utf-8') as f:
            json.dump(extractor.missing_judges_cases, f, indent=2, ensure_ascii=False)
        print(f"💾 Manual review list saved to: cases_needing_manual_review.json")

if __name__ == "__main__":
    main_clean()