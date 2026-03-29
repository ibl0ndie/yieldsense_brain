import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px

# Setup page
st.set_page_config(page_title="YieldSense: Uniswap V3 Predictive Dashboard", layout="wide")

st.title("🛡️ YieldSense: Uniswap V3 Risk & Benefit Predictor")
st.markdown("Predicting Safety and Benefit for Liquidity Pools using Historical Data.")

# Load data
@st.cache_data
def load_data():
    pools_df = pd.read_csv('data/uniswap_v3_pools.csv')
    return pools_df

pools_df = load_data()

# Load models
@st.cache_resource
def load_models():
    reg = joblib.load('models/benefit_regressor.joblib')
    cls = joblib.load('models/safety_classifier.joblib')
    return reg, cls

model_reg, model_cls = load_models()

# Sidebar filters
st.sidebar.header("Filter Pools")
tier_filter = st.sidebar.multiselect("Risk Tier", [1, 2, 3], default=[1, 2, 3])
min_tvl = st.sidebar.number_input("Min TVL ($)", value=1000000, step=100000)

filtered_df = pools_df[(pools_df['tier'].isin(tier_filter)) & (pools_df['tvlUsd'] >= min_tvl)]

# Feature preparation for prediction on current pools
# We need the same features as training: ['apy', 'apy_volatility_7d', 'apy_ma_7d', 'apy_change', 'tier', 'tvlUsd_y', 'sigma', 'mu']
# For current pools, we'll approximate 'apy_volatility_7d' and 'apy_ma_7d' with static values from DefiLlama where available
# Or just use the defaults they provide.

def get_predictions(df):
    features_list = ['apy', 'apyPct7D', 'apyMean30d', 'apyPct1D', 'tier', 'tvlUsd', 'sigma', 'mu']
    # Mapping our current pool columns to model features roughly
    # Note: Model was trained on specific names. We must match them.
    X = pd.DataFrame()
    X['apy'] = df['apy']
    X['apy_volatility_7d'] = df['sigma'] * 10 # Rough proxy if needed
    X['apy_ma_7d'] = df['apyMean30d']
    X['apy_change'] = df['apyPct1D']
    X['tier'] = df['tier']
    X['tvlUsd_y'] = df['tvlUsd']
    X['sigma'] = df['sigma']
    X['mu'] = df['mu']
    
    X = X.fillna(0)
    preds = model_reg.predict(X)
    return preds

if not filtered_df.empty:
    filtered_df['predicted_apy_7d'] = get_predictions(filtered_df)
    
    # Display top recommended pools
    st.subheader("🚀 Top Recommended Pools (by Predicted APY)")
    cols = ['symbol', 'tier', 'tvlUsd', 'apy', 'predicted_apy_7d']
    display_df = filtered_df[cols].sort_values('predicted_apy_7d', ascending=False)
    
    # Format
    display_df['tvlUsd'] = display_df['tvlUsd'].apply(lambda x: f"${x:,.0f}")
    display_df['apy'] = display_df['apy'].apply(lambda x: f"{x:.2f}%")
    display_df['predicted_apy_7d'] = display_df['predicted_apy_7d'].apply(lambda x: f"{x:.2f}%")
    
    st.table(display_df.head(10))

    # Risk Visualization
    st.subheader("📊 Risk vs. Benefit")
    fig = px.scatter(filtered_df, x="sigma", y="predicted_apy_7d", 
                     color="tier", size="tvlUsd", hover_name="symbol",
                     labels={"sigma": "Volatility (Sigma)", "predicted_apy_7d": "Predicted 7d APY (%)"},
                     title="Pool Volatility vs. Predicted Yield")
    st.plotly_chart(fig, use_container_width=True)

    # Stablecoin Kill Switch Simulation
    st.subheader("🚨 Stablecoin Peg Monitor (Mock)")
    st.info("Simulating Chainlink Oracle Feed for de-peg detection.")
    st.warning("Kill Switch: If a stablecoin deviates >1% from $1.00, it's flagged as RED.")
    
    stables_in_view = filtered_df[filtered_df['tier'] == 1]['symbol'].unique()
    for s in stables_in_view:
        # Mock price feed
        import random
        price = 1.0 + random.uniform(-0.02, 0.005) # simulate potential de-peg
        status = "✅ SAFE" if 0.99 <= price <= 1.01 else "❌ DE-PEGGED (KILL SWITCH)"
        color = "green" if "SAFE" in status else "red"
        st.markdown(f"**{s}**: {price:.4f} USD - <span style='color:{color}'>{status}</span>", unsafe_allow_html=True)

else:
    st.write("No pools found matching the criteria.")
