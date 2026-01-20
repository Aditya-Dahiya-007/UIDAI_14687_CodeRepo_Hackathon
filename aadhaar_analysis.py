import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- CONFIGURATION ---
DATA_FILES = [
    'api_data_aadhar_enrolment_0_500000.csv',
    'api_data_aadhar_enrolment_500000_1000000.csv',
    'api_data_aadhar_enrolment_1000000_1006029.csv'
]
OUTPUT_DIR = 'output_images'

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_data(files):
    """Loads and concatenates multiple CSV files."""
    print("Loading data...")
    dfs = []
    for f in files:
        if os.path.exists(f):
            dfs.append(pd.read_csv(f))
        else:
            print(f"Warning: File {f} not found. Skipping.")
    
    if not dfs:
        raise FileNotFoundError("No data files found. Please ensure CSVs are in the directory.")
    
    return pd.concat(dfs, ignore_index=True)

def clean_data(df):
    """Performs data cleaning, state harmonization, and de-duplication."""
    print("Cleaning data...")
    
    # 1. Harmonize State Names
    state_map = {
        'Westbengal': 'West Bengal', 'WEST BENGAL': 'West Bengal', 'West Bangal': 'West Bengal',
        'Odisha': 'Odisha', 'Orissa': 'Odisha', 'ODISHA': 'Odisha',
        'Jammu and Kashmir': 'Jammu & Kashmir', 'Jammu And Kashmir': 'Jammu & Kashmir',
        'Andhra Pradesh': 'Andhra Pradesh', 'andhra pradesh': 'Andhra Pradesh',
        'Pondicherry': 'Puducherry',
        'Dadra and Nagar Haveli': 'DNH & DD', 'Daman and Diu': 'DNH & DD'
    }
    df['state'] = df['state'].replace(state_map).str.strip().str.title()
    
    # 2. Remove Garbage Rows
    df = df[df['state'] != '100000']
    
    # 3. Parse Dates
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
    
    # 4. Aggregate Duplicates (Date + Location)
    # This fixes the issue of multiple entries for the same pincode on the same day
    df_agg = df.groupby(['date', 'state', 'district', 'pincode']).sum().reset_index()
    
    return df_agg

def feature_engineering(df):
    """Calculates DER and Adult Share metrics."""
    print("Feature Engineering...")
    
    # Feature 1: Delayed Enrolment Ratio (State Level)
    state_stats = df.groupby('state')[['age_0_5', 'age_5_17', 'age_18_greater']].sum()
    state_stats['total'] = state_stats.sum(axis=1)
    # Avoid division by zero
    state_stats = state_stats[state_stats['total'] > 0]
    state_stats['DER'] = state_stats['age_5_17'] / (state_stats['age_0_5'] + state_stats['age_5_17'])
    
    # Feature 2: Monthly Trends
    df['month'] = df['date'].dt.to_period('M')
    monthly_trend = df.groupby('month')[['age_0_5', 'age_5_17', 'age_18_greater']].sum()
    
    # Feature 3: Pincode Anomalies
    pincode_stats = df.groupby(['state', 'pincode'])[['age_0_5', 'age_5_17', 'age_18_greater']].sum()
    pincode_stats['total'] = pincode_stats.sum(axis=1)
    pincode_stats['adult_share'] = pincode_stats['age_18_greater'] / pincode_stats['total']
    
    return state_stats, monthly_trend, pincode_stats

def generate_visualizations(state_stats, monthly_trend, pincode_stats):
    """Generates and saves the 3 key insights plots."""
    print(f"Generating plots in {OUTPUT_DIR}...")
    
    # Plot 1: Delayed Enrolment Ratio (DER)
    plt.figure(figsize=(12, 7))
    major_states = state_stats[state_stats['total'] > 5000].sort_values('DER', ascending=False)
    top_bottom_states = pd.concat([major_states.head(5), major_states.tail(5)])
    
    sns.barplot(x=top_bottom_states.index, y=top_bottom_states['DER'], palette='coolwarm_r')
    plt.title('The "School-Force" Gap: Delayed Enrolment Ratio by State', fontsize=14)
    plt.ylabel('Delayed Enrolment Ratio (Higher is Worse)')
    plt.xticks(rotation=45, ha='right')
    plt.axhline(0.3, color='green', linestyle='--', label='Healthy Threshold (<0.3)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/delayed_enrolment_ratio.png', dpi=300)
    plt.close()
    
    # Plot 2: Monthly Trend
    plt.figure(figsize=(12, 6))
    monthly_trend.index = monthly_trend.index.astype(str)
    monthly_trend[['age_0_5', 'age_5_17']].plot(kind='bar', stacked=True, color=['#1f77b4', '#ff7f0e'], figsize=(12, 6))
    plt.title('The "September Surge": Enrolment Volume Spikes in Q3 2025', fontsize=14)
    plt.ylabel('Enrolments')
    plt.legend(['Age 0-5 (Birth)', 'Age 5-17 (School)'])
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/monthly_trend.png', dpi=300)
    plt.close()
    
    # Plot 3: Anomaly Scatter
    plt.figure(figsize=(12, 7))
    subset_pincodes = pincode_stats[pincode_stats['total'] > 50]
    
    # Normal points
    normal = subset_pincodes[subset_pincodes['adult_share'] <= 0.5]
    plt.scatter(normal['total'], normal['adult_share'], color='grey', alpha=0.3, s=20, label='Normal')
    
    # Anomalies
    anomalies = subset_pincodes[subset_pincodes['adult_share'] > 0.5]
    plt.scatter(anomalies['total'], anomalies['adult_share'], color='red', alpha=0.8, s=50, label='Anomaly (>50% Adults)')
    
    plt.title('Anomaly Detection: "Ghost" Adult Enrolments', fontsize=14)
    plt.xlabel('Total Enrolments (Pincode Volume)')
    plt.ylabel('Adult Share (0-1)')
    plt.axhline(0.5, color='darkred', linestyle='--')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/anomaly_scatter.png', dpi=300)
    plt.close()

if __name__ == "__main__":
    # Execution Pipeline
    df_raw = load_data(DATA_FILES)
    df_clean = clean_data(df_raw)
    state_stats, monthly_trend, pincode_stats = feature_engineering(df_clean)
    generate_visualizations(state_stats, monthly_trend, pincode_stats)
    print("Analysis Complete. Images saved.")