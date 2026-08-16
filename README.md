# Credit Card Fraud Detection

A simple **anomaly detection model** for identifying potentially fraudulent credit card transactions.

## How it works

- Loads the Credit Card Fraud dataset
- Uses the PCA-transformed `V1`–`V28` features
- Learns the **mean and variance** of normal transactions
- Models each feature using a **Gaussian distribution**
- Calculates the total log probability of a transaction
- Uses a threshold to classify transactions as **Normal** or **Anomaly**

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib

## From Scratch

The core statistical components are implemented manually, including:

- Mean
- Variance
- Gaussian Probability Density Function
- Log probability
- Anomaly classification

No machine-learning library such as Scikit-learn is used.
