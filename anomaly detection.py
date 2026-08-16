import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(r"C:\Users\advai\Downloads\creditcard.csv")

# =========================
# SELECT ONLY NORMAL DATA
# =========================

normal = df[df['Class'] == 0]
fraud = df[df['Class'] == 1]

# =========================
# CHOOSE FEATURES
# =========================

# Using only PCA columns
features = [f'V{i}' for i in range(1, 29)]

# =========================
# VISUALIZE DISTRIBUTIONS
# =========================

plt.figure(figsize=(20, 40))

for i, col in enumerate(features, 1):

    plt.subplot(14, 2, i)

    plt.hist(normal[col], bins=50)

    plt.title(col)

plt.tight_layout()
plt.show()

# =========================
# MEAN FUNCTION
# =========================

def mean(x):

    return sum(x) / len(x)

# =========================
# VARIANCE FUNCTION
# =========================

def variance(x):

    m = mean(x)

    return sum((xi - m) ** 2 for xi in x) / len(x)

# =========================
# GAUSSIAN PDF
# =========================

def gaussian(x, mu, var):

    coeff = 1.0 / np.sqrt(2 * np.pi * var)

    exponent = np.exp(
        -0.5 * ((x - mu) ** 2) / var
    )

    return coeff * exponent

# =========================
# TRAINING PHASE
# LEARN MU AND VARIANCE
# =========================

mus = {}
vars = {}

for col in features:

    mus[col] = mean(normal[col])

    vars[col] = variance(normal[col])

# =========================
# FUNCTION TO COMPUTE
# TOTAL LOG PROBABILITY
# =========================

def total_log_probability(row):

    log_p = 0

    for col in features:

        prob = gaussian(
            row[col],
            mus[col],
            vars[col]
        )

        # avoid log(0)
        prob = max(prob, 1e-300)

        log_p += np.log(prob)

    return log_p

# =========================
# TEST ON NORMAL SAMPLE
# =========================

normal_row = normal.iloc[0]

normal_log_p = total_log_probability(normal_row)

print("Normal Sample Log Probability:")
print(normal_log_p)

# =========================
# TEST ON FRAUD SAMPLE
# =========================

fraud_row = fraud.iloc[0]

fraud_log_p = total_log_probability(fraud_row)

print("\nFraud Sample Log Probability:")
print(fraud_log_p)

# =========================
# THRESHOLD
# =========================

epsilon = -50

# =========================
# CLASSIFICATION
# =========================

print("\nNormal Sample Prediction:")

if normal_log_p < epsilon:

    print("Anomaly")

else:

    print("Normal")

print("\nFraud Sample Prediction:")

if fraud_log_p < epsilon:

    print("Anomaly")

else:

    print("Normal")

# =========================
# CHECK MULTIPLE EXAMPLES
# =========================

print("\n===== NORMAL EXAMPLES =====")

for i in range(5):

    row = normal.iloc[i]

    log_p = total_log_probability(row)

    print(f"Normal {i}: {log_p}")

print("\n===== FRAUD EXAMPLES =====")

for i in range(5):

    row = fraud.iloc[i]

    log_p = total_log_probability(row)

    print(f"Fraud {i}: {log_p}")
