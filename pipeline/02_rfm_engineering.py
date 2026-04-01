import pandas as pd
import datetime as dt
import os
import sys

# Add parent directory to sys.path to import path_utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from path_utils import CLEANED_DATA_PATH, RFM_FEATURES_PATH

def engineer_rfm_features():
    print("Starting RFM feature engineering...")
    
    # Load cleaned data
    if not os.path.exists(CLEANED_DATA_PATH):
        print(f"Error: Cleaned data not found at {CLEANED_DATA_PATH}. Run 01_data_cleaning.py first.")
        return

    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=['InvoiceDate'])
    print(f"Loaded {len(df)} rows of cleaned data.")

    # Calculate Total Sum
    df['TotalSum'] = df['Quantity'] * df['Price']

    # Set snapshot date
    snapshot_date = df['InvoiceDate'].max() + dt.timedelta(days=1)
    print(f"Snapshot date: {snapshot_date}")

    # Aggregate RFM features
    rfm = df.groupby('Customer ID').agg({
        'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
        'Invoice': 'nunique',
        'TotalSum': 'sum'
    })

    # Rename columns
    rfm.rename(columns={
        'InvoiceDate': 'Recency',
        'Invoice': 'Frequency',
        'TotalSum': 'Monetary'
    }, inplace=True)

    # Save RFM features
    rfm.to_csv(RFM_FEATURES_PATH)
    print(f"RFM features saved to {RFM_FEATURES_PATH}")
    print(rfm.head())

if __name__ == "__main__":
    engineer_rfm_features()
