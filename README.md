# 🛡️ MailGuard AI — Intelligent Email Spam Detection

<p align="center">

  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python">
  <img src="https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit">
  <img src="https://img.shields.io/badge/Machine-Learning-purple?style=for-the-badge">
  <img src="https://img.shields.io/badge/NLP-TF--IDF-orange?style=for-the-badge">
  <img src="https://img.shields.io/badge/Model-Naive%20Bayes-green?style=for-the-badge">
</p>

<p align="center">

  <strong>
    An intelligent machine learning application that detects
    spam emails using Natural Language Processing and
    Multinomial Naive Bayes.
  </strong>

</p>

---

## 🌟 Overview

**MailGuard AI** is a machine-learning-powered email spam
detection application built with Python and Streamlit.

The application analyzes email content using NLP preprocessing,
TF-IDF vectorization, and a Multinomial Naive Bayes classifier
to determine whether an email is:

- 🚨 Spam
- ✅ Not Spam

The project also provides an interactive web interface with
prediction probabilities, email statistics, prediction history,
sample emails, and animated prediction results.

---



## 🧠 Machine Learning Pipeline

```text
                Email Message
                      │
                      ▼
             ┌─────────────────┐
             │ Text Cleaning   │
             │   NLTK / NLP    │
             └────────┬────────┘
                      │
                      ▼
             ┌─────────────────┐
             │ TF-IDF          │
             │ Vectorization   │
             └────────┬────────┘
                      │
                      ▼
             ┌─────────────────┐
             │ Multinomial     │
             │ Naive Bayes     │
             └────────┬────────┘
                      │
                      ▼
             ┌─────────────────┐
             │ Prediction      │
             └────────┬────────┘
                      │
             ┌────────┴────────┐
             ▼                 ▼
          🚨 SPAM          ✅ NOT SPAM