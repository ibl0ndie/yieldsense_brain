import pandas as pd
import numpy as np
import os

def preprocess_data():
    if not os.path.exists('data/historical_data.csv'):
        print("Historical data not found. Run fetch_data.py first.")
        return

    hist_df = pd.read_csv('data/historical_data.csv')
    pools_df = pd.read_csv('data/uniswap_v3_pools.csv')

    # Convert timestamp to datetime
    # DefiLlama timestamps are ISO strings in this case
    hist_df['date'] = pd.to_datetime(hist_df['timestamp'])
    hist_df = hist_df.sort_values(['pool_id', 'date'])

    # Feature Engineering for each pool
    processed_data = []

    for pool_id, group in hist_df.groupby('pool_id'):
        group = group.copy()
        
        # Calculate Rolling Volatility (7-day rolling std of APY)
        group['apy_volatility_7d'] = group['apy'].rolling(window=7).std()
        
        # Calculate Target: Next 7-day average APY
        group['target_apy_7d'] = group['apy'].shift(-7).rolling(window=7).mean()
        
        # Additional features
        group['apy_ma_7d'] = group['apy'].rolling(window=7).mean()
        group['apy_change'] = group['apy'].diff()
        
        before_drop = len(group)
        # Drop rows where we don't have enough history or target
        essential_cols = ['apy', 'apy_volatility_7d', 'target_apy_7d', 'apy_ma_7d', 'apy_change']
        group = group.dropna(subset=essential_cols)
        after_drop = len(group)
        # print(f"Pool {pool_id}: {before_drop} -> {after_drop} rows")
        
        if after_drop > 0:
            processed_data.append(group)

    if not processed_data:
        print("No enough data to process.")
        return

    final_df = pd.concat(processed_data)
    
    # Merge with pool metadata (tier, tvlUsd, etc.)
    # We use static features from pools_df and time-series from final_df
    final_df = final_df.merge(pools_df[['pool', 'symbol', 'tier', 'tvlUsd', 'sigma', 'mu']], 
                              left_on='pool_id', right_on='pool', how='left')
    
    final_df.to_csv('data/processed_data.csv', index=False)
    print(f"Processed data saved to data/processed_data.csv. Shape: {final_df.shape}")

if __name__ == "__main__":
    preprocess_data()
