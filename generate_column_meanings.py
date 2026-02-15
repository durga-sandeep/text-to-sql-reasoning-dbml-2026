#!/usr/bin/env python3
import os
import json
import pandas as pd
import configparser
from pathlib import Path

def generate_column_meanings(db_path):
    """
    Generate column_meaning.json from database description CSV files.
    
    Args:
        db_path: Path to the databases directory
    
    Returns:
        Dictionary with column meanings in the format:
        {database}|{table}|{column} -> meaning
    """
    column_meanings = {}
    
    # Iterate through each database directory
    for db_name in os.listdir(db_path):
        db_dir = os.path.join(db_path, db_name)
        
        # Skip if not a directory
        if not os.path.isdir(db_dir):
            continue
            
        # Look for database_description directory
        desc_dir = os.path.join(db_dir, 'database_description')
        if not os.path.exists(desc_dir):
            print(f"Warning: No database_description found for {db_name}")
            continue
        
        # Process each CSV file in the description directory
        for csv_file in os.listdir(desc_dir):
            if not csv_file.endswith('.csv'):
                continue
                
            # Table name is the filename without .csv extension
            table_name = csv_file[:-4]
            csv_path = os.path.join(desc_dir, csv_file)
            
            try:
                # Read the CSV file, trying different encodings
                try:
                    df = pd.read_csv(csv_path)
                except UnicodeDecodeError:
                    # Try latin-1 encoding if UTF-8 fails
                    try:
                        df = pd.read_csv(csv_path, encoding='latin-1')
                    except:
                        # Try Windows-1252 encoding as last resort
                        df = pd.read_csv(csv_path, encoding='cp1252')
                
                # Process each row to extract column meanings
                for _, row in df.iterrows():
                    # Get the original column name
                    if 'original_column_name' not in df.columns:
                        print(f"Warning: No 'original_column_name' column in {csv_path}")
                        continue
                    
                    column_name = str(row['original_column_name']).strip()
                    if pd.isna(column_name) or column_name == 'nan':
                        continue
                    
                    # Build the meaning from available fields
                    meaning_parts = []
                    
                    # Add column description if available
                    if 'column_description' in df.columns and pd.notna(row['column_description']):
                        desc = str(row['column_description']).strip()
                        if desc and desc != 'nan':
                            meaning_parts.append(desc)
                    
                    # Add value description if available
                    if 'value_description' in df.columns and pd.notna(row['value_description']):
                        val_desc = str(row['value_description']).strip()
                        if val_desc and val_desc != 'nan':
                            meaning_parts.append(val_desc)
                    
                    # Only add if we have some meaning
                    if meaning_parts:
                        key = f"{db_name}|{table_name}|{column_name}"
                        meaning = '. '.join(meaning_parts)
                        column_meanings[key] = meaning
                        
            except Exception as e:
                print(f"Error processing {csv_path}: {e}")
                continue
    
    return column_meanings


def main():
    # Read config file
    config_file = 'config.ini'
    config = configparser.ConfigParser()
    config.read(config_file)
    
    # Get paths from config
    db_path = config['PATHS']['db_path']
    columns_path = config['PATHS']['columns_path']
    
    print(f"Reading databases from: {db_path}")
    print(f"Will write column meanings to: {columns_path}")
    
    # Generate column meanings
    column_meanings = generate_column_meanings(db_path)
    
    print(f"\nGenerated {len(column_meanings)} column meanings")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(columns_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Write to JSON file
    with open(columns_path, 'w') as f:
        json.dump(column_meanings, f, indent=2)
    
    print(f"Successfully wrote column meanings to {columns_path}")
    
    # Show a few examples
    print("\nExample entries:")
    for i, (key, value) in enumerate(list(column_meanings.items())[:5]):
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()