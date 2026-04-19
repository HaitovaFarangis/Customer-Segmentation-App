import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import  StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import umap
import plotly.express as px
# ---------- TITLE ----------

st.title("Customer Segmentation App")
st.write("KMeans clustering with PCA and UMAP visualization")

# ------------Data------------
def load_data():
    df = pd.read_csv('https://drive.google.com/file/d/1elKKupNm2EO_3ft_XukKLToAS8G_Hdrn/view?usp=classroom_web&authuser=0')
    df.drop(columns = ['CustomerID'], inplace =True)
    df["Gender"] = df["Gender"].map({"Male":1, "Female":0})
    return df
df = load_data()


# ---------- PREPROCESS ----------

X = df.select_dtypes(include="number")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------- SIDEBAR ----------

with st.sidebar:
    st.title("Settings")
    k = st.slider("Choose number of clusters: " ,2,10,6)
    reducer2=None
    method = st.radio("Method: ", ["PCA", "UMAP", "Both"])

# ---------- REDUCTION ----------

if method == "PCA":
    titlse = "PCA"
    reducer1 = PCA(n_components =  2)
elif method == "UMAP":
    titlse = "UMAP"
    reducer1 = umap.UMAP(n_components =  2, random_state = 42)
elif method == "Both":
    titlse = "UMAP"
    reducer1 = umap.UMAP(n_components =  2, random_state = 42)
    reducer2 = PCA(n_components =  2)

X_reduced = reducer1.fit_transform(X_scaled)
    
# ---------- MODEL ----------
    
model  =KMeans(n_clusters  = k,random_state = 42)
labels = model.fit_predict(X_scaled)

# ------------Method------------
# st.write(st.columns(1))

if(reducer2!=None):
    col1, col2= st.columns(2)

    X_reduced2 = reducer2.fit_transform(X_scaled)
    with col2: 
        fig = px.scatter(
            x=X_reduced2[:,0],
            y=X_reduced2[:,1],
            color = labels.astype(str),
            title = f"PCA with {k} clusters",
        )
        st.plotly_chart(fig)
else:
    col1= st.container()
    
# ------------Plot------------
with col1 :
    fig = px.scatter(
        x=X_reduced[:,0],
        y=X_reduced[:,1],
        color = labels.astype(str),
        title  = f"{titlse} with {k} clusters"
    )
    st.plotly_chart(fig)
