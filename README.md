# 🌿 The Iris Herbarium & Classification Index

An editorial-style, interactive Botanical Machine Learning web application and research notebook designed to automate the taxonomic classification of *Iris* flower species using physical morphological measurements.

🔗 **Live Interactive App:** https://iris-species-classification-herbarium-lnxhsxr68yyfpwtuegkin8.streamlit.app/  
📊 **Kaggle Notebook:** https://www.kaggle.com/code/dhruviraval13/the-iris-herbarium-ml-classification
---

## 📖 Project Overview
Manual identification of *Iris* species (*Iris-setosa*, *Iris-versicolor*, and *Iris-virginica*) by measuring sepal and petal dimensions is time-consuming and prone to human error. This project implements a multi-algorithm Machine Learning classification engine wrapped in a **19th-Century Botanical Field Journal** interface.

### 🧪 Evaluation Protocol
Per the assignment specifications, the models are trained strictly on a **50% random split (75 samples)** and evaluated against **100% of the dataset (150 samples)** to benchmark generalization performance.

| Algorithm | Training Split | Evaluation Scope | Overall Accuracy |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | 50% (75 samples) | 100% (150 samples) | **~96.7%** |
| **K-Nearest Neighbours (k=5)** | 50% (75 samples) | 100% (150 samples) | **~95.3%** |
| **Naive Bayes (GaussianNB)** | 50% (75 samples) | 100% (150 samples) | **~95.3%** |

---

## ✨ Key Features
* **Live SVG Morphology Renderer:** Dynamically scales and recolors petal and sepal geometry in real time as measurements change.
* **Three-Model Consensus Engine:** Compares predictions and confidence probabilities across Logistic Regression, KNN, and Naive Bayes simultaneously.
* **Automated Botanist Field Notes:** Calculates percentage variance between the input specimen and archival species averages.
* **Specimen DNA Radar & 3D Cluster Space:** Interactive Plotly visualizations comparing specimen proportions against the full dataset.

---

## 🛠️ Tech Stack
* **Language:** Python 3
* **Machine Learning:** Scikit-Learn, Pandas, NumPy
* **Frontend & Visualization:** Streamlit, Plotly, Custom HTML/CSS/SVG

---

## 🚀 Run Locally
```bash
git clone [https://github.com/YOUR-USERNAME/The-Iris-Herbarium-ML.git](https://github.com/YOUR-USERNAME/The-Iris-Herbarium-ML.git)
cd The-Iris-Herbarium-ML
pip install -r requirements.txt
streamlit run app.py
