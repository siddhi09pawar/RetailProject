import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from scipy.stats import zscore

st.set_page_config(page_title="Customer Dashboard", layout="wide")
st.title("📊 Customer Transaction Dashboard")

# --- Upload CSVs ---
st.sidebar.header("Upload CSV Files")
file1 = st.sidebar.file_uploader("Upload Transactions CSV", type="csv")
file2 = st.sidebar.file_uploader("Upload Responses CSV", type="csv")

if file1 and file2:
    # Read CSVs
    df_trans = pd.read_csv(file1)
    df_resp = pd.read_csv(file2)

    # Clean column names
    df_trans.columns = df_trans.columns.str.strip().str.lower()
    df_resp.columns = df_resp.columns.str.strip().str.lower()

    # Merge explicitly on customer_id
    if 'customer_id' not in df_trans.columns or 'customer_id' not in df_resp.columns:
        st.error("Column 'customer_id' not found in one of the files.")
    else:
        df = pd.merge(df_trans, df_resp, on='customer_id', how='inner')

        # Clean merged df columns again
        df.columns = df.columns.str.strip().str.lower()
        st.subheader("Merged Dataset Preview")
        st.dataframe(df.head())

        # --- Detect numeric columns ---
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

        # --- Summary Stats ---
        st.subheader("Summary Statistics")
        if numeric_cols:
            st.write(df[numeric_cols].describe())
        else:
            st.write("No numeric columns found for summary statistics.")

        # --- Charts ---
        st.subheader("Visualizations")
        if numeric_cols:
            st.write("### Histogram")
            col_to_plot = st.selectbox("Select numeric column for histogram", numeric_cols)
            fig, ax = plt.subplots()
            sns.histplot(df[col_to_plot], kde=True, ax=ax)
            st.pyplot(fig)

            st.write("### Correlation Heatmap")
            fig, ax = plt.subplots()
            sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', ax=ax)
            st.pyplot(fig)
        else:
            st.write("No numeric columns found for charts.")

        # --- Outliers Detection ---
        st.subheader("Outliers Detection (Z-score)")
        if numeric_cols:
            z_scores = df[numeric_cols].apply(zscore)
            outliers = (z_scores.abs() > 3).sum()
            st.write(outliers)
        else:
            st.write("No numeric columns found for outlier detection.")

        # --- Predictions ---
        st.subheader("Predict Responses")
        if 'response' in df.columns and 'tran_amount' in df.columns:
            X = df[['tran_amount']]
            y = df['response']
            
            if st.button("Train & Predict Response"):
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)
                st.write("Predictions for test set:")
                st.write(predictions[:10])
        else:
            st.write("Columns `tran_amount` or `response` not found for prediction.")

        # --- RFM Segmentation ---
        st.subheader("RFM Segmentation")
        if 'trans_date' in df.columns and 'tran_amount' in df.columns:
            df['trans_date'] = pd.to_datetime(df['trans_date'])
            snapshot_date = df['trans_date'].max() + pd.Timedelta(days=1)

            rfm = df.groupby('customer_id').agg({
                'trans_date': lambda x: (snapshot_date - x.max()).days,
                'customer_id': 'count',
                'tran_amount': 'sum'
            }).rename(columns={
                'trans_date':'Recency',
                'customer_id':'Frequency',
                'tran_amount':'Monetary'
            })

            # RFM scores
            rfm['R_Score'] = pd.qcut(rfm['Recency'], 4, labels=[4,3,2,1])
            rfm['F_Score'] = pd.qcut(rfm['Frequency'], 4, labels=[1,2,3,4])
            rfm['M_Score'] = pd.qcut(rfm['Monetary'], 4, labels=[1,2,3,4])
            rfm['RFM_Segment'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)
            rfm['RFM_Score'] = rfm[['R_Score','F_Score','M_Score']].sum(axis=1)

            st.write(rfm.head())
        else:
            st.write("Columns `trans_date` or `tran_amount` not found for RFM segmentation.")

else:
    st.info("Please upload both CSV files to continue.")

