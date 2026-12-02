#!/usr/bin/env python3
"""
BibTeX validation script to check for common issues
"""
import re
import sys
from collections import defaultdict

def parse_bibtex_file(filepath):
    """Parse BibTeX file and extract entries"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find all entries
    entry_pattern = r'@(\w+)\{([^,]+),\s*(.*?)\n\}'
    entries = []
    
    for match in re.finditer(entry_pattern, content, re.DOTALL):
        entry_type = match.group(1)
        cite_key = match.group(2)
        fields_text = match.group(3)
        
        # Parse fields
        fields = {}
        field_pattern = r'(\w+)\s*=\s*\{([^}]*)\}|(\w+)\s*=\s*"([^"]*)"'
        for field_match in re.finditer(field_pattern, fields_text):
            if field_match.group(1):
                fields[field_match.group(1)] = field_match.group(2)
            elif field_match.group(3):
                fields[field_match.group(3)] = field_match.group(4)
        
        entries.append({
            'type': entry_type,
            'key': cite_key,
            'fields': fields
        })
    
    return entries

def validate_entry(entry):
    """Validate a single BibTeX entry"""
    issues = []
    entry_type = entry['type'].lower()
    key = entry['key']
    fields = entry['fields']
    
    # Required fields by entry type
    required_fields = {
        'article': ['author', 'title', 'journal', 'year'],
        'book': ['author', 'title', 'publisher', 'year'],
        'inproceedings': ['author', 'title', 'booktitle', 'year'],
        'proceedings': ['title', 'year'],
        'techreport': ['author', 'title', 'institution', 'year'],
        'misc': ['title'],
    }
    
    # Check for required fields
    if entry_type in required_fields:
        for req_field in required_fields[entry_type]:
            if req_field not in fields:
                issues.append(f"Missing required field '{req_field}'")
    
    # Check for key/year mismatch
    if 'year' in fields:
        year_in_key = re.search(r'(\d{4})', key)
        year_in_field = re.search(r'(\d{4})', fields['year'])
        if year_in_key and year_in_field:
            if year_in_key.group(1) != year_in_field.group(1):
                issues.append(f"Year mismatch: key has {year_in_key.group(1)} but year field has {year_in_field.group(1)}")
    
    # Check for placeholder values
    if 'year' in fields:
        if '?' in fields['year'] or 'xxxx' in fields['year'].lower():
            issues.append(f"Placeholder value in year field: {fields['year']}")
    
    # Check for placeholder arXiv numbers
    if any('xxxx.xxxxx' in str(v) for v in fields.values()):
        issues.append("Placeholder arXiv number found")
    
    # Check for "and others" in author field
    if 'author' in fields and 'and others' in fields['author']:
        issues.append("Non-standard 'and others' in author field (use full names or leave to style)")
    
    # Check entry type consistency
    if entry_type == 'article':
        if 'journal' in fields and 'arxiv' in fields['journal'].lower():
            issues.append("arXiv preprints should be @misc or @unpublished, not @article")
    
    if entry_type == 'book':
        if 'institution' in fields:
            issues.append("Entry has 'institution' field but is typed as @book (should be @techreport)")
        if fields.get('publisher', '').lower() == 'technical report':
            issues.append("Entry has 'publisher = {Technical Report}' but is @book (should be @techreport)")
    
    return issues

def main():
    if len(sys.argv) < 2:
        print("Usage: python validate_bib.py <bibfile>")
        sys.exit(1)
    
    bibfile = sys.argv[1]
    
    print(f"Validating {bibfile}...\n")
    print("=" * 80)
    
    entries = parse_bibtex_file(bibfile)
    
    total_issues = 0
    issues_by_entry = defaultdict(list)
    
    for entry in entries:
        issues = validate_entry(entry)
        if issues:
            issues_by_entry[entry['key']] = issues
            total_issues += len(issues)
    
    if total_issues == 0:
        print("✓ No issues found! BibTeX file looks good.")
    else:
        print(f"Found {total_issues} issue(s) in {len(issues_by_entry)} entry/entries:\n")
        
        for key, issues in sorted(issues_by_entry.items()):
            entry = next(e for e in entries if e['key'] == key)
            print(f"\n@{entry['type']}{{{key}, ...}}")
            print("-" * 80)
            for i, issue in enumerate(issues, 1):
                print(f"  {i}. {issue}")
    
    print("\n" + "=" * 80)
    print(f"\nTotal entries checked: {len(entries)}")
    print(f"Entries with issues: {len(issues_by_entry)}")
    print(f"Total issues: {total_issues}")
    
    return 0 if total_issues == 0 else 1

if __name__ == '__main__':
    sys.exit(main())

