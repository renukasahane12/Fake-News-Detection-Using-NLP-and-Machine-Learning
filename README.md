# 📰 Fake News Detection using NLP and Machine Learning

## 📌 Project Overview

This project detects whether a news article is **Fake** or **Real** using Natural Language Processing (NLP) and Machine Learning.

The model is trained on the **WELFake Dataset** using **TF-IDF** and **Linear SVM** (or **Logistic Regression** if that's what you're using).

A **Streamlit** web application provides a simple interface for users to enter news text and receive a prediction.

---

## 🚀 Features

- Detects Fake or Real News
- NLP text preprocessing
- TF-IDF Vectorization
- Machine Learning classification
- Streamlit web interface
- Easy to use

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Streamlit
- Joblib

---

## 📂 Project Structure

```text
Fake News Detection
│
├── dataset/
├── model/
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Dataset

Dataset: **WELFake Dataset**

Download it from Kaggle and place it inside the `dataset` folder before training the model.

---

## ▶️ Install Required Libraries

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python train_model.py
```

---

## ▶️ Run the Web Application

```bash
streamlit run app.py
```

---

## 📸 Sample Output

- Enter a news article.
- Click **Predict**.
- The application displays **Real News** or **Fake News**.

---

## ⚠️ Limitations

- The model predicts based on patterns learned from the training dataset.
- It does not verify facts from trusted news websites.
- Some unseen or unusual news articles may be classified incorrectly.

---

## 👩‍💻 Author

**Renuka Sahane**