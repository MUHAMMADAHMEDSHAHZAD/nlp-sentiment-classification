# 🎬 IMDB Movie Review Sentiment Analysis

A Natural Language Processing (NLP) project that classifies movie reviews as **positive** or **negative** using classical machine learning techniques. Built as a follow-up project to a Customer Churn Prediction (classification) project, applying similar ML workflow principles to unstructured text data.

## 📌 Overview

This project takes raw, unstructured movie review text and builds a machine learning pipeline to automatically predict sentiment. It covers the full NLP workflow: text cleaning, feature engineering with TF-IDF, model training, comparison, and error analysis.

## 📂 Dataset

- **Source:** [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (Kaggle)
- **Size:** ~50,000 labeled movie reviews (positive/negative)
- **Note:** The raw CSV file (~63 MB) is not included in this repository due to GitHub's file size limits. Please download it directly from the Kaggle link above to reproduce this project.

After removing duplicate entries, the working dataset contained **49,583 unique reviews**, nearly perfectly balanced:
- Positive: 24,885
- Negative: 24,698

## 🛠️ Approach

1. **Data Cleaning**
   - Removed HTML tags (e.g., `<br />`) leftover from web-scraped reviews
   - Removed punctuation and numbers, converted text to lowercase
   - Removed duplicate reviews
   - Removed English stopwords (e.g., "the", "is", "a") using NLTK

2. **Exploratory Data Analysis (EDA)**
   - Analyzed review length distribution across sentiment classes
   - Generated word clouds to visualize the most frequent words in positive vs. negative reviews

3. **Feature Engineering**
   - Converted cleaned text into numeric features using **TF-IDF Vectorization** (top 5,000 features)

4. **Model Training & Comparison**
   - Trained and evaluated three classical ML models:
     - Logistic Regression
     - Multinomial Naive Bayes
     - Linear Support Vector Machine (SVM)

5. **Evaluation & Error Analysis**
   - Compared models using Accuracy, Precision, Recall, and F1 Score
   - Generated a confusion matrix for the best-performing model
   - Manually reviewed misclassified examples to understand model limitations

## 📊 Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **Logistic Regression** ⭐ | **0.888** | 0.879 | 0.901 | **0.889** |
| Linear SVM | 0.882 | 0.876 | 0.891 | 0.884 |
| Naive Bayes | 0.855 | 0.850 | 0.863 | 0.857 |

**Best Model: Logistic Regression**, achieving ~88.8% accuracy and the highest F1 score among all three models tested.

### Confusion Matrix (Logistic Regression)

| | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | 4,321 | 619 |
| **Actual Positive** | 495 | 4,482 |

## 💡 Key Insights

- **Review length showed no strong correlation with sentiment** — positive and negative reviews had a nearly identical length distribution, indicating that word choice, not review length, is the key predictor of sentiment.
- **Logistic Regression outperformed both Naive Bayes and SVM**, consistent with results from the earlier Customer Churn project where Logistic Regression also proved to be the strongest baseline model.
- **Misclassification errors were fairly balanced** between false positives (619) and false negatives (495), suggesting the model isn't systematically biased toward either class.
- **Most misclassifications occurred in reviews with mixed or nuanced sentiment** — e.g., negative reviews that used positive descriptive words ("good acting," "great atmosphere") before ultimately expressing disappointment. This is an expected limitation of a bag-of-words approach like TF-IDF, which doesn't capture context, negation, or sarcasm the way sequential models (e.g., LSTMs or Transformers) can.

## 🧰 Tech Stack

- **Language:** Python
- **Data Handling:** Pandas
- **Text Processing:** NLTK, Regular Expressions (re)
- **Feature Engineering:** Scikit-learn (TfidfVectorizer)
- **Modeling:** Scikit-learn (Logistic Regression, Multinomial Naive Bayes, Linear SVM)
- **Visualization:** Matplotlib, Seaborn, WordCloud
- **Model Persistence:** Joblib

## 🚀 How to Run

1. Download the dataset from the [Kaggle link](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) above and place `IMDB Dataset.csv` in the project directory.
2. Install dependencies:
