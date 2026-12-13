# Iris-Flower-Classification
An interactive Iris Flower Classification project using Python and Machine Learning. Implements Logistic Regression, Gaussian Naive Bayes, and KNN with GridSearchCV to classify flower species, compare model performance, visualize results, and make real-time predictions using Streamlit.

# 🌸 Iris Flower Classification using Machine Learning

## 📌 Project Overview

This project focuses on classifying Iris flowers into their respective species using Machine Learning algorithms. It uses the Iris dataset and implements three classification models to predict flower species based on sepal and petal measurements.

The project also includes an interactive web application built using Streamlit, allowing users to enter flower measurements and get predictions.

## 🎯 Objectives

- Understand and implement supervised machine learning algorithms.
- Perform data preprocessing and feature selection.
- Train and evaluate multiple classification models.
- Compare model performance using evaluation metrics.
- Build an interactive application for real-time predictions.

## 📊 Dataset

The Iris dataset contains 150 records divided into three flower species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

**Features used:**
- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

The `Id` column is excluded from model training because it is only a record identifier.

## 🤖 Machine Learning Algorithms

Three classification algorithms are implemented:

1. **Logistic Regression** – A supervised learning algorithm used for classification.
2. **Gaussian Naive Bayes** – A probabilistic classification algorithm based on Bayes' theorem.
3. **K-Nearest Neighbors (KNN)** – A distance-based algorithm that classifies data points based on their nearest neighbors.

### Model Optimization

- StandardScaler is used for feature scaling in KNN.
- GridSearchCV is used to find the optimal number of neighbors.
- 5-fold cross-validation is used for hyperparameter tuning.

## ⚙️ Model Training

The dataset is divided into:

- Training Data: 50%
- Testing Data: 50%

A `random_state` of 42 is used to ensure reproducibility.

The 50:50 split follows the project exercise instructions.

## 📈 Model Evaluation

The models are evaluated using:

- Accuracy Score
- Confusion Matrix
- Classification Report
- Precision
- Recall
- F1-Score

These metrics help compare the performance of the three classification algorithms.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Jupyter Notebook

## 💻 Streamlit Application Features

The interactive web application includes:

- **Project Overview:** Dataset summary and species distribution.
- **Model Evaluation:** Compare the performance of all three models.
- **Confusion Matrix:** Visual representation of classification results.
- **Make a Prediction:** Enter flower measurements and predict the species.
- **Dataset Explorer:** View the Iris dataset.

## 📂 Project Structure

```text
Iris-Flower-Classification/
│
├── Iris_flower.ipynb
├── Iris.csv
├── app.py
├── requirements.txt
└── README.md
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Keshav9676/Iris-Flower-Classification.git
```

### 2. Navigate to the project directory

```bash
cd Iris-Flower-Classification
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 🌐 Live Demo

**Live Application:** Add your deployed Streamlit URL here.

## 📁 GitHub Repository

**Source Code:** Add your GitHub repository URL here.

## 📚 Learning Outcomes

Through this project, I gained practical experience in:

- Data preprocessing and feature selection.
- Implementing supervised machine learning algorithms.
- Feature scaling and hyperparameter tuning.
- Model evaluation and comparison.
- Building and deploying interactive applications using Streamlit.

## 👨‍💻 Author

**Keshav Kumar**

B.Tech | Computer Science & Engineering (Data Science)

---

⭐ If you find this project useful, consider giving the repository a star!
