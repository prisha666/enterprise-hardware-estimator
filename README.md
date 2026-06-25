🏢 Enterprise Hardware Procurement Estimator

🌐 Live Demo: [Click here to access the live application](https://enterprise-hardware-estimator-ntebzfmftdrpmdnisgwrlz.streamlit.app/)

A robust, end-to-end Machine Learning web application designed to predict the market value of B2B workstations and corporate laptops based on detailed hardware specifications.

Built with Streamlit and XGBoost, this tool allows IT departments and procurement teams to estimate hardware costs dynamically.

🚀 Features

Interactive UI: A clean, professional dashboard built with Streamlit, tailored for enterprise use cases.

Dynamic Model Caching: Bypasses traditional .pkl version mismatch errors by utilizing Streamlit's @st.cache_resource. The data pipeline cleans the dataset and trains the XGBoost model natively on the server during the initial boot, ensuring 100% environment compatibility and zero downtime.

Advanced Feature Engineering: Automatically processes complex categorical hardware strings (e.g., extracting PPI from screen resolutions, splitting hybrid HDD/SSD storage capacities, and categorizing CPU/GPU architectures).

🛠️ Tech Stack

Frontend: Streamlit

Machine Learning: XGBoost, Scikit-Learn (Pipelines, ColumnTransformer, OneHotEncoder)

Data Processing: Pandas, NumPy

Deployment: Streamlit Community Cloud

📂 Project Structure

app.py - The main application script containing the Streamlit UI, data cleaning functions, and the model training pipeline.

laptop_data.csv - The raw Kaggle dataset containing specifications and prices of ~1,300 laptops.

requirements.txt - Python dependencies required to run the project.

📈 Model Performance

The underlying prediction engine uses an XGBoost Regressor wrapped in a Scikit-Learn Pipeline. The target variable (Price) is log-transformed during training to handle outliers and right-skewed pricing data, then exponentially reverted during the final prediction to output actual currency formatting.
