import pandas as pd
import os
import sys

# Add parent directory to sys.path to import path_utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from path_utils import RAW_DATA_PATH, CLEANED_DATA_PATH

def clean_data():
    print("Starting data cleaning...")
    
    # Load data
    try:
        # The dataset might be large, use encoding if needed
        df = pd.read_csv(RAW_DATA_PATH, encoding='ISO-8859-1')
        print(f"Loaded {len(df)} rows.")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 1. Drop rows with missing Customer ID
    df = df.dropna(subset=['Customer ID'])
    print(f"Rows after dropping missing Customer ID: {len(df)}")

    # 2. Convert Customer ID to integer
    df['Customer ID'] = df['Customer ID'].astype(int)

    # 3. Remove cancelled invoices (Invoice starting with 'C')
    df = df[~df['Invoice'].astype(str).str.contains('C', na=False)]
    print(f"Rows after removing cancellations: {len(df)}")

    # 4. Remove negative Quantity and zero/negative Price
    df = df[df['Quantity'] > 0]
    df = df[df['Price'] > 0]
    print(f"Rows after filtering Quantity and Price: {len(df)}")

    # 5. Filter for United Kingdom (cleaner data as instructed)
    df = df[df['Country'] == 'United Kingdom']
    print(f"Rows after filtering for UK: {len(df)}")

    # 6. Convert InvoiceDate to datetime
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    # Save cleaned data
    df.to_csv(CLEANED_DATA_PATH, index=False)
    print(f"Cleaned data saved to {CLEANED_DATA_PATH}")

if __name__ == "__main__":
    clean_data()
