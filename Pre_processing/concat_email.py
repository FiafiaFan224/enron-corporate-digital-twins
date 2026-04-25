#!/usr/bin/env python3
"""
Script to concatenate all email files from each person's folder in the Enron dataset.
Creates one text file per person containing all their emails.
"""

import os
from pathlib import Path

def concatenate_person_emails(person_dir, output_dir):
    """
    Concatenate all files from a person's directory into a single text file.
    """
    person_name = person_dir.name
    output_file = output_dir / f"{person_name}.txt"
    
    print(f"Processing {person_name}...")
    
    file_count = 0
    error_count = 0
    
    with open(output_file, 'w', encoding='utf-8', errors='ignore') as outfile:
        # Write header
        outfile.write(f"{'='*80}\n")
        outfile.write(f"Concatenated emails for: {person_name}\n")
        outfile.write(f"{'='*80}\n\n")
        
        # Walk through all subdirectories and files
        for root, dirs, files in os.walk(person_dir):
            for filename in sorted(files):
                file_path = Path(root) / filename
                
                # Skip hidden files and non-text files
                if filename.startswith('.'):
                    continue
                
                try:
                    # Read the file
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as infile:
                        content = infile.read()
                    
                    # Write separator and file info
                    relative_path = file_path.relative_to(person_dir)
                    outfile.write(f"\n{'='*80}\n")
                    outfile.write(f"FILE: {relative_path}\n")
                    outfile.write(f"{'='*80}\n\n")
                    
                    # Write content
                    outfile.write(content)
                    outfile.write("\n\n")
                    
                    file_count += 1
                    
                    # Progress indicator every 100 files
                    if file_count % 100 == 0:
                        print(f"  Processed {file_count} files...")
                
                except Exception as e:
                    error_count += 1
                    print(f"  Error reading {file_path}: {e}")
    
    print(f"  Completed: {file_count} files concatenated, {error_count} errors")
    print(f"  Output: {output_file}")
    return file_count, error_count


def main():
    # Define paths
    base_dir = Path("/Users/jf3677/Dropbox/Fall2025/Enron_prj/Preliminary_Analysis/")
    enron_data_dir = base_dir / "maildir"
    output_dir = base_dir / "concatenated_emails"
    
    # Create output directory
    output_dir.mkdir(exist_ok=True)
    
    print(f"Enron Email Concatenation Script")
    print(f"{'='*80}")
    print(f"Source directory: {enron_data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*80}\n")
    
    # Get all person directories
    person_dirs = [d for d in enron_data_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    person_dirs.sort()
    
    print(f"Found {len(person_dirs)} person directories to process\n")
    
    # Process each person's directory
    total_files = 0
    total_errors = 0
    
    for i, person_dir in enumerate(person_dirs, 1):
        print(f"[{i}/{len(person_dirs)}] ", end="")
        files, errors = concatenate_person_emails(person_dir, output_dir)
        total_files += files
        total_errors += errors
        print()
    
    # Summary
    print(f"\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    print(f"Total person directories processed: {len(person_dirs)}")
    print(f"Total files concatenated: {total_files}")
    print(f"Total errors: {total_errors}")
    print(f"Output location: {output_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()