import requests
import pandas as pd
import time
import os

def fetch_uniswap_v3_pools():
    url = "https://yields.llama.fi/pools"
    response = requests.get(url)
    data = response.json()
    
    if data['status'] == 'success':
        df = pd.DataFrame(data['data'])
        # Filter for Uniswap V3 on Ethereum
        df_uni = df[(df['project'] == 'uniswap-v3') & (df['chain'] == 'Ethereum')]
        return df_uni
    else:
        raise Exception("Failed to fetch data from DefiLlama")

def fetch_historical_pool_data(pool_id):
    url = f"https://yields.llama.fi/chart/{pool_id}"
    response = requests.get(url)
    data = response.json()
    
    if data['status'] == 'success':
        df = pd.DataFrame(data['data'])
        # Convert timestamp to datetime if possible, or just keep as is for now
        # DefiLlama yields chart data usually has 'timestamp' and 'apy'
        df['pool_id'] = pool_id
        return df
    else:
        return pd.DataFrame()

def classify_tier(row):
    symbol = str(row['symbol']).upper()
    
    # Tier 1: Stablecoin/Stablecoin
    stables = ['USDC', 'USDT', 'DAI', 'FRAX', 'LUSD', 'UST', 'MAI', 'PYUSD', 'USDS', 'EURC']
    
    tokens = symbol.split('-')
    if len(tokens) >= 2:
        t1, t2 = tokens[0], tokens[1]
        if t1 in stables and t2 in stables:
            return 1 # Safe
        
        # Tier 2: Major Pairs
        majors = ['WETH', 'ETH', 'WBTC', 'BTC', 'CBETH', 'STETH', 'RETH']
        if (t1 in majors and t2 in stables) or (t1 in stables and t2 in majors) or (t1 in majors and t2 in majors):
            return 2 # Moderate
            
    # Tier 3: Risky (Altcoins/Meme coins)
    return 3 # Risky

if __name__ == "__main__":
    print("Fetching Uniswap V3 pools from DefiLlama...")
    df_uni = fetch_uniswap_v3_pools()
    
    # Filter out very low TVL
    df_uni = df_uni[df_uni['tvlUsd'] > 50000]
    
    # Classify tiers
    df_uni['tier'] = df_uni.apply(classify_tier, axis=1)
    
    os.makedirs('data', exist_ok=True)
    df_uni.to_csv('data/uniswap_v3_pools.csv', index=False)
    print(f"Saved {len(df_uni)} pools to data/uniswap_v3_pools.csv")
    
    # Fetch historical data for top 30 pools to keep it manageable
    top_pools = df_uni.sort_values('tvlUsd', ascending=False).head(30)
    all_historical = []
    
    for i, row in top_pools.iterrows():
        pool_id = row['pool']
        symbol = row['symbol']
        print(f"Fetching historical data for {symbol} ({pool_id}) [{len(all_historical)+1}/30]...")
        hist_df = fetch_historical_pool_data(pool_id)
        if not hist_df.empty:
            all_historical.append(hist_df)
        time.sleep(0.5) # Rate limiting
        
    if all_historical:
        combined_hist = pd.concat(all_historical)
        combined_hist.to_csv('data/historical_data.csv', index=False)
        print("Saved historical data to data/historical_data.csv")
