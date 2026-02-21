import streamlit as st
import pandas as pd
import numpy as np
import time
import os
from fraud_detection import FraudDetectionSystem

# Page Config
st.set_page_config(
    page_title="HDC Live Fraud Detection",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CACHED SYSTEM LOADING ---
@st.cache_resource
def get_dataset():
    """Cache dataset loading separately with memory optimization."""
    try:
        # Load efficiently: Keep first 20k rows (mostly normal) + All Fraud from rest
        # This drastically reduces memory usage from ~150MB to ~15MB
        dfs = []
        chunk_size = 20000
        first_chunk = True
        
        with pd.read_csv('creditcard.csv', chunksize=chunk_size) as reader:
            for chunk in reader:
                if first_chunk:
                    dfs.append(chunk)
                    first_chunk = False
                else:
                    # Only keep fraud samples from subsequent chunks
                    fraud_only = chunk[chunk['Class'] == 1]
                    if not fraud_only.empty:
                        dfs.append(fraud_only)
                        
        df = pd.concat(dfs, ignore_index=True)
        return df
    except FileNotFoundError:
        return None

def load_or_train_system(df_full):
    """Loads model from disk if exists, else trains."""
    if os.path.exists("hdc_model.pkl"):
        print("Loading model from disk...")
        system = FraudDetectionSystem.load_model("hdc_model.pkl")
    else:
        print("Training new model...")
        system = FraudDetectionSystem(D=10000, n_bins=5)
        df_normal = df_full[df_full['Class'] == 0]
        system.train(df_normal, max_samples=5000)
        system.save_model("hdc_model.pkl")
    
    # Recalculate threshold logic just in case (cheap)
    return system

# --- UI LOGIC ---
st.title("📡 HDC Real-Time Fraud Detection")

df_full = get_dataset()
if df_full is None:
    st.error("Error: 'creditcard.csv' not found.")
    st.stop()

# Initialize System
if 'system' not in st.session_state:
    with st.spinner("Starting System Kernel..."):
        st.session_state['system'] = load_or_train_system(df_full)
        # Determine Threshold on the fly (store in session)
        if 'threshold' not in st.session_state:
            # Quick val
            val_mix = pd.concat([
                df_full[df_full['Class']==0].iloc[5000:5200],
                df_full[df_full['Class']==1].iloc[:40]
            ])
            res = st.session_state['system'].test(val_mix)
            sim_n = res[res['actual']=='NORMAL']['sim'].mean()
            sim_f = res[res['actual']=='FRAUD']['sim'].mean()
            st.session_state['threshold'] = (sim_n + sim_f) / 2

system = st.session_state['system']
threshold = st.session_state['threshold']
start_btn = True

# TABS
tab1, tab2 = st.tabs(["🔍 Manual Inspection", "🌊 Live Stream Dashboard"])

# --- TAB 1: MANUAL ---
with tab1:
    st.info("Manually inspect specific transactions from the dataset.")
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Input")
        pattern_type = st.radio("Simulate Pattern:", ["Normal", "Fraud"])
        if st.button("Load Random Case"):
            c_code = 0 if pattern_type == "Normal" else 1
            sample = system.get_random_sample(df_full, c_code)
            st.session_state['manual_sample'] = sample
            
    with col2:
        st.subheader("Analysis")
        if 'manual_sample' in st.session_state:
            sample = st.session_state['manual_sample']
            # Allow Amount Edit
            amt = st.number_input("Amount ($)", value=float(sample['Amount']))
            sample['Amount'] = amt
            
            if st.button("Analyze Now"):
                sim = system.predict_one(sample)
                
                # Logic
                is_fraud = False
                if system.direction == "normal_high":
                    if sim < threshold: is_fraud = True
                else:
                    if sim >= threshold: is_fraud = True
                
                # Display
                st.metric("HDC Similarity", f"{sim:.4f}", delta=f"Threshold: {threshold:.4f}")
                
                if is_fraud:
                    st.error("🚨 FRAUD DETECTED")
                else:
                    st.success("✅ NORMAL TRANSACTION")
                
                with st.expander("Show Features"):
                    st.write(sample)

# --- TAB 2: LIVE STREAM ---
with tab2:
    st.subheader("Real-Time Transaction Monitoring")
    st.markdown("Simulating incoming transaction stream...")
    
    col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
    kpi_total = col_kpi1.empty()
    kpi_fraud = col_kpi2.empty()
    kpi_last = col_kpi3.empty()
    
    chart_place = st.empty()
    log_place = st.empty()
    
    # State for streaming
    if 'stream_data' not in st.session_state:
        st.session_state['stream_data'] = []
        st.session_state['fraud_count'] = 0
        st.session_state['total_count'] = 0
        
    start_stream = st.button("Start/Resume Stream")
    stop_stream = st.button("Stop Stream")
    
    if start_stream:
        while True:
            # Generate random transaction (mostly normal, occasional fraud)
            is_anomaly = np.random.random() < 0.10 # 10% fraud rate for demo
            c_code = 1 if is_anomaly else 0
            
            sample = system.get_random_sample(df_full, c_code)
            sim = system.predict_one(sample)
            
            # Check Fraud
            is_fraud_pred = False
            if system.direction == "normal_high":
                if sim < threshold: is_fraud_pred = True
            else:
                if sim >= threshold: is_fraud_pred = True
            
            # Update Stats
            st.session_state['total_count'] += 1
            if is_fraud_pred:
                st.session_state['fraud_count'] += 1
                
            # Append Data
            new_row = {"id": st.session_state['total_count'], "similarity": sim, "threshold": threshold, "is_fraud": is_fraud_pred}
            st.session_state['stream_data'].append(new_row)
            if len(st.session_state['stream_data']) > 50:
                st.session_state['stream_data'].pop(0)
                
            # Update KPIs
            kpi_total.metric("Total Transactions", st.session_state['total_count'])
            kpi_fraud.metric("Fraud Detected", st.session_state['fraud_count'])
            kpi_last.metric("Last Similarity", f"{sim:.4f}", delta_color="inverse" if is_fraud_pred else "normal")
            
            # Update Chart
            chart_df = pd.DataFrame(st.session_state['stream_data'])
            chart_place.line_chart(chart_df[['similarity', 'threshold']])
            
            # Update Log (Show last 5)
            log_txt = ""
            for item in reversed(st.session_state['stream_data'][-5:]):
                icon = "🚨" if item['is_fraud'] else "✅"
                log_txt += f"{icon} Tx #{item['id']} - Sim: {item['similarity']:.4f}\n"
            log_place.text(log_txt)
            
            time.sleep(0.5) # Simulate delay
            
            # Hacky break? No simple way to stop loop in Streamlit without rerun
            # User must click Stop which triggers rerun
