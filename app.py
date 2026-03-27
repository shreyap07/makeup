
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_curve
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="Makeup Analytics", layout="wide")

st.markdown("<h1 style='text-align:center;color:#FF4B6E;'>💄 Makeup Analytics Dashboard</h1>", unsafe_allow_html=True)

df = pd.read_csv("data.csv")

# Sidebar filters
st.sidebar.header("Filters")
usage_filter = st.sidebar.multiselect("Usage", df["Usage"].unique(), default=df["Usage"].unique())

df = df[df["Usage"].isin(usage_filter)]

# Encoding
df_enc = df.copy()
le = LabelEncoder()
for col in df_enc.select_dtypes(include='object').columns:
    df_enc[col] = le.fit_transform(df_enc[col])

# KPIs
col1,col2,col3 = st.columns(3)
col1.metric("Total Customers", len(df))
col2.metric("Avg Spending", int(df["Spending"].mean()))
col3.metric("Purchase Rate", str(round(df["Purchase"].mean()*100,2))+"%")

# Charts
c1,c2 = st.columns(2)

with c1:
    fig1 = px.histogram(df, x="Spending", color="Usage", title="Spending Distribution")
    st.plotly_chart(fig1, use_container_width=True)

with c2:
    fig2 = px.pie(df, names="Product", title="Product Preference")
    st.plotly_chart(fig2, use_container_width=True)

# ML
X=df_enc.drop("Purchase",axis=1)
y=df_enc["Purchase"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)

model=RandomForestClassifier()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)

st.subheader("Model Performance")
col1,col2,col3,col4 = st.columns(4)
col1.metric("Accuracy", round(accuracy_score(y_test,y_pred),2))
col2.metric("Precision", round(precision_score(y_test,y_pred),2))
col3.metric("Recall", round(recall_score(y_test,y_pred),2))
col4.metric("F1 Score", round(f1_score(y_test,y_pred),2))

# ROC
y_prob=model.predict_proba(X_test)[:,1]
fpr,tpr,_=roc_curve(y_test,y_prob)
roc_df=pd.DataFrame({"FPR":fpr,"TPR":tpr})
st.line_chart(roc_df)

# Feature importance
imp=pd.DataFrame({"Feature":X.columns,"Importance":model.feature_importances_})
imp=imp.sort_values(by="Importance",ascending=False)
st.bar_chart(imp.set_index("Feature"))

# Clustering
st.subheader("Customer Segments")
kmeans=KMeans(n_clusters=3)
df["Cluster"]=kmeans.fit_predict(X)
st.dataframe(df.head())

# Association
st.subheader("Association Rules")
basket=pd.get_dummies(df["Product"])
freq=apriori(basket,min_support=0.1,use_colnames=True)
rules=association_rules(freq,metric="confidence",min_threshold=0.5)
st.dataframe(rules[["antecedents","consequents","confidence","lift"]])

# Prediction
st.subheader("Predict New Customer")

age=st.slider("Age",18,50)
income=st.selectbox("Income",[20000,40000,80000,120000])
usage=st.selectbox("Usage",["Daily","Weekly","Occasional"])
pain=st.selectbox("Pain",["Shade","Price","Quality"])
product=st.selectbox("Product",["Lipstick","Foundation","Kajal","Blush","Concealer"])

input_df=pd.DataFrame([[age,income,usage,pain,product,1000]],
columns=X.columns)

for col in input_df.select_dtypes(include='object').columns:
    input_df[col]=le.fit_transform(input_df[col])

pred=model.predict(input_df)
st.success(f"Prediction: {'Likely' if pred[0]==1 else 'Unlikely'}")

# Upload
st.subheader("Upload New Data")
uploaded=st.file_uploader("Upload CSV", type=["csv"])

if uploaded:
    new_df=pd.read_csv(uploaded)
    st.write(new_df.head())
