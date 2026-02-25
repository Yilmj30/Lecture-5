import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Configuración de la página
st.set_page_config(page_title="Iris Classifier Expert", layout="wide")

st.title("Iris Dataset: Clasificación y Fronteras de Decisión")
st.markdown("""
Esta app permite explorar diferentes modelos de Machine Learning para clasificar flores de Iris y visualizar cómo el modelo "divide" el espacio de los datos.
""")

# --- SIDEBAR: CONFIGURACIÓN ---
st.sidebar.header("Configuración del Modelo")

# 1. Selección de Modelo
classifier_name = st.sidebar.selectbox(
    "Selecciona el Clasificador",
    ("SVM", "KNN", "Random Forest")
)

# 2. Hiperparámetros dinámicos
def add_parameter_ui(clf_name):
    params = dict()
    if clf_name == "SVM":
        C = st.sidebar.slider("C (Regularización)", 0.01, 10.0)
        kernel = st.sidebar.selectbox("Kernel", ("linear", "poly", "rbf"))
        params["C"] = C
        params["kernel"] = kernel
    elif clf_name == "KNN":
        K = st.sidebar.slider("K (Vecinos)", 1, 15, 5)
        params["K"] = K
    else: # Random Forest
        max_depth = st.sidebar.slider("Max Depth", 2, 15, 7)
        n_estimators = st.sidebar.slider("N Estimators", 1, 100, 10)
        params["max_depth"] = max_depth
        params["n_estimators"] = n_estimators
    return params

params = add_parameter_ui(classifier_name)

# --- CARGA DE DATOS ---
@st.cache_data
def load_data():
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    return X, y, iris.target_names, iris.feature_names

X, y, target_names, feature_names = load_data()

# --- LÓGICA DE MODELADO ---
def get_classifier(clf_name, params):
    if clf_name == "SVM":
        clf = SVC(C=params["C"], kernel=params["kernel"], probability=True)
    elif clf_name == "KNN":
        clf = KNeighborsClassifier(n_neighbors=params["K"])
    else:
        clf = RandomForestClassifier(n_estimators=params["n_estimators"], 
                                    max_depth=params["max_depth"], random_state=123)
    return clf

clf = get_classifier(classifier_name, params)

# Split de datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# --- VISUALIZACIÓN DE RESULTADOS ---
col1, col2 = st.columns(2)

with col1:
    st.subheader(f"Métricas: {classifier_name}")
    acc = accuracy_score(y_test, y_pred)
    st.write(f"**Accuracy:** {acc:.2f}")
    
    # Matriz de Confusión
    fig_cm, ax_cm = plt.subplots()
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicho")
    plt.ylabel("Real")
    st.pyplot(fig_cm)

with col2:
    st.subheader("Fronteras de Decisión (PCA)")
    # Para graficar en 2D, reducimos a 2 componentes principales
    pca = PCA(2)
    X_pca = pca.fit_transform(X)
    
    # Re-entrenamos brevemente con 2D para la visualización
    clf.fit(X_pca, y)
    
    # Crear malla (mesh grid)
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                         np.arange(y_min, y_max, 0.1))
    
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    fig_dec, ax_dec = plt.subplots()
    ax_dec.contourf(xx, yy, Z, alpha=0.4, cmap='viridis')
    scatter = ax_dec.scatter(X_pca[:, 0], X_pca[:, 1], c=y, s=30, edgecolor='k', cmap='viridis')
    ax_dec.set_xlabel("Principal Component 1")
    ax_dec.set_ylabel("Principal Component 2")
    st.pyplot(fig_dec)

# Reporte detallado expandible
with st.expander("Ver Reporte de Clasificación Detallado"):
    st.text(classification_report(y_test, y_pred, target_names=target_names))
