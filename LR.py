import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# 1. Load Data
iris = load_iris()
X = iris.data
y = iris.target

# 2. Make it Binary (Setosa vs Others)
# Setosa is class 0. We'll make it 1, and everything else 0.
y_binary = (y == 0).astype(int)

# 3. Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.3, random_state=42)

# 4. Perform Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# 5. Predict
y_pred = model.predict(X_test)

# 6. Evaluate Performance
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nDetailed Report:")
print(classification_report(y_test, y_pred))















from scipy.stats import chi2_contingency
import numpy as np

# Data from image
aptitude = [85, 65, 50, 68, 87, 74, 65, 96, 68, 94, 73, 84, 85, 87, 91]
jobprof = [70, 90, 80, 89, 88, 86, 78, 67, 86, 90, 92, 94, 99, 93, 87]

# Create a contingency table (stacking the two rows)
data = np.array([aptitude, jobprof])

# Perform Chi-Square Test
chi2, p, dof, expected = chi2_contingency(data)

print(f"Chi-Square Statistic: {chi2:.4f}")
print(f"P-value: {p:.4f}")

# Conclusion
alpha = 0.05
if p < alpha:
    print("Conclusion: Reject Null Hypothesis (There is a significant association)")
else:
    print("Conclusion: Fail to Reject Null Hypothesis (No significant association)")
