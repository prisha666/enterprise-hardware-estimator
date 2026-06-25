import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb

# 1. Premium Page Configuration
st.set_page_config(
    page_title="Hardware Procurement Estimator", 
    page_icon="🏢", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    .stButton>button {width: 100%; border-radius: 5px; height: 3em; background-color: #0d6efd; color: white; font-weight: bold;}
    </style>
    """, unsafe_allow_html=True)

# 2. Dynamic Model Training (Cached so it only runs once and takes 1 second!)
@st.cache_resource(show_spinner="Initializing ML Engine & Training Data...")
def load_and_train_model():
    df = pd.read_csv('laptop_data.csv')
    
    # --- DATA CLEANING (Bulletproofed against NaN errors) ---
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    df['Ram'] = df['Ram'].astype(str).str.replace('GB', '').astype(int)
    df['Weight'] = df['Weight'].astype(str).str.replace('kg', '').astype(float)
    
    df['TouchScreen'] = df['ScreenResolution'].apply(lambda x: 1 if 'Touchscreen' in str(x) else 0)
    df['IPS'] = df['ScreenResolution'].apply(lambda x: 1 if 'IPS' in str(x) else 0)
    new = df['ScreenResolution'].str.split('x', n=1, expand=True)
    df['X_res'] = new[0].str.replace(',', '').str.findall(r'\d+\.?\d+').apply(lambda x: x[0]).astype(int)
    df['Y_res'] = new[1].astype(int)
    df['Pixel_Per_Inch'] = (((df['X_res']**2) + (df['Y_res']**2))**0.5 / df['Inches']).astype(float)
    
    df['Cpu Name'] = df['Cpu'].apply(lambda x: " ".join(str(x).split()[0:3]))
    def fetch_processor(text):
        if text == 'Intel Core i7' or text == 'Intel Core i5' or text == 'Intel Core i3': return text
        elif text.split()[0] == 'Intel': return 'Other Intel Processor'
        else: return 'AMD Processor'
    df['Cpu Brand'] = df['Cpu Name'].apply(fetch_processor)
    
    df['Memory'] = df['Memory'].astype(str).replace(r'\.0', '', regex=True).str.replace('GB', '').str.replace('TB', '000')
    new = df['Memory'].str.split("+", n=1, expand=True)
    df['first'] = new[0].str.strip()
    df['second'] = new[1].str.strip().fillna("0")
    
    df['Layer1HDD'] = df['first'].apply(lambda x: 1 if "HDD" in str(x) else 0)
    df['Layer1SSD'] = df['first'].apply(lambda x: 1 if "SSD" in str(x) else 0)
    df['Layer2HDD'] = df['second'].apply(lambda x: 1 if "HDD" in str(x) else 0)
    df['Layer2SSD'] = df['second'].apply(lambda x: 1 if "SSD" in str(x) else 0)
    
    df['first'] = df['first'].str.replace(r'\D', '', regex=True).replace('', '0').astype(int)
    df['second'] = df['second'].str.replace(r'\D', '', regex=True).replace('', '0').astype(int)
    
    df['HDD'] = (df['first'] * df['Layer1HDD'] + df['second'] * df['Layer2HDD'])
    df['SSD'] = (df['first'] * df['Layer1SSD'] + df['second'] * df['Layer2SSD'])
    
    df['GPU Brand'] = df['Gpu'].apply(lambda x: str(x).split()[0])
    df = df[df['GPU Brand'] != 'ARM']
    
    def cat_os(inp):
        if inp in ['Windows 10', 'Windows 7', 'Windows 10 S']: return 'Windows'
        elif inp in ['macOS', 'Mac OS X']: return 'Mac'
        else: return 'Others/No OS/Linux'
    df['os'] = df['OpSys'].apply(cat_os)
    
    df.rename(columns={'Ram': 'Ram(GB)', 'Weight': 'Weight(kg)'}, inplace=True)
    
    # --- PIPELINE TRAINING ---
    X = df[['Company', 'TypeName', 'Ram(GB)', 'Weight(kg)', 'TouchScreen', 'IPS', 'Pixel_Per_Inch', 'Cpu Brand', 'SSD', 'HDD', 'GPU Brand', 'os']]
    y = np.log(df['Price'])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=2)
    
    try: ohe = OneHotEncoder(sparse_output=False, drop='first')
    except TypeError: ohe = OneHotEncoder(sparse=False, drop='first')
        
    step1 = ColumnTransformer(transformers=[('col_tnf', ohe, [0, 1, 4, 5, 7, 10, 11])], remainder='passthrough')
    step2 = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1)
    
    pipe = Pipeline([('step1', step1), ('step2', step2)])
    pipe.fit(X_train, y_train)
    
    return pipe, df

# Load the model directly from our function, bypassing broken pickle files
try:
    pipe, df = load_and_train_model()
except Exception as e:
    st.error(f"Critical System Error initializing data: {e}")
    st.stop()

# 3. Sidebar and UI layout
st.title("🏢 Enterprise Hardware Procurement")
st.markdown("### Workstation Market Value Estimator v2.1")
st.divider()

with st.sidebar:
    st.header("⚙️ Core Specifications")
    company = st.selectbox('Hardware Vendor', df['Company'].unique())
    type_name = st.selectbox('Workstation Category', df['TypeName'].unique())
    os = st.selectbox('Operating System', df['os'].unique())
    weight = st.slider('Max Chassis Weight (kg)', min_value=0.5, max_value=5.0, value=1.5, step=0.1)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Performance Components")
    cpu = st.selectbox('Processor Model', df['Cpu Brand'].unique())
    ram = st.select_slider('Memory (RAM) in GB', options=[2, 4, 6, 8, 12, 16, 24, 32, 64], value=8)
    gpu = st.selectbox('Graphics Processing Unit', df['GPU Brand'].unique())
    
    st.write("Storage Configuration")
    sub_col_1, sub_col_2 = st.columns(2)
    with sub_col_1: hdd = st.selectbox('HDD Storage (GB)', [0, 128, 256, 512, 1024, 2048])
    with sub_col_2: ssd = st.selectbox('SSD Storage (GB)', [0, 8, 128, 256, 512, 1024])

with col2:
    st.subheader("Display Configuration")
    screen_size = st.number_input('Screen Size (Inches)', min_value=10.0, max_value=18.0, value=15.5, step=0.5)
    resolution = st.selectbox('Screen Resolution', ['1920x1080','1366x768','1600x900','3840x2160','3200x1800','2880x1800','2560x1600','2560x1440','2304x1440'])
    display_opts1, display_opts2 = st.columns(2)
    with display_opts1: touchscreen = st.checkbox('Touchscreen Enabled')
    with display_opts2: ips = st.checkbox('IPS Panel')

st.divider()

# 4. Prediction Engine
if st.button('Generate B2B Estimate'):
    touch_val = 1 if touchscreen else 0
    ips_val = 1 if ips else 0
    
    try:
        X_res = int(resolution.split('x')[0])
        Y_res = int(resolution.split('x')[1])
        ppi = ((X_res**2) + (Y_res**2))**0.5 / screen_size
    except:
        ppi = 100.0 
        
    query_df = pd.DataFrame({
        'Company': [company],
        'TypeName': [type_name],
        'Ram(GB)': [int(ram)],
        'Weight(kg)': [float(weight)],
        'TouchScreen': [int(touch_val)],
        'IPS': [int(ips_val)],
        'Pixel_Per_Inch': [float(ppi)],
        'Cpu Brand': [cpu],
        'SSD': [int(ssd)],
        'HDD': [int(hdd)],
        'GPU Brand': [gpu],
        'os': [os]
    })
    
    try:
        predicted_price = int(np.exp(pipe.predict(query_df)[0]))
        st.success("✅ Analysis Complete")
        st.metric(label=f"Estimated Market Value per Unit ({company} {type_name})", value=f"₹ {predicted_price:,}")
    except Exception as e:
        st.error(f"Prediction Error: {e}")