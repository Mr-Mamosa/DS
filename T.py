from scipy.stats import ttest_ind
import pandas as pd
import numpy as np

# Data
scores = [72, 88, 64, 74, 67, 79, 85, 75, 89, 77]
print(np.mean(scores))
pop_mean = 70

# Perform T-Test
t_stat, p_value = ttest_ind(scores, pop_mean)

print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.4f}")

# Conclusion (using alpha = 0.05)
if p_value < 0.05:
    print("Conclusion: Reject Null Hypothesis (Significant difference)")
else:
    print("Conclusion: Fail to Reject Null Hypothesis (No significant difference)")







from sklearn.preprocessing import StandardScaler, MinMaxScaler
import numpy as np

# Sample data (representing features like Room Number or Tax)
data = np.array([[6.5], [4.2], [7.8], [5.9], [9.1]])

# 1. Standardization (Mean=0, StdDev=1)
scaler_std = StandardScaler()
standardized = scaler_std.fit_transform(data)

# 2. Normalization (Range 0 to 1)
scaler_minmax = MinMaxScaler()
normalized = scaler_minmax.fit_transform(data)

print("Original Data:\n", data.flatten())
print("Standardized:\n", standardized.flatten())
print("Normalized:\n", normalized.flatten())







from scipy import stats

# Data
group1 = [85, 95, 100, 80, 90, 97, 104, 95, 88, 92, 94, 99]
group2 = [83, 85, 96, 92, 100, 104, 94, 95, 88, 90, 93, 94]

# Perform Independent Two-Sample T-Test
t_stat, p_value = stats.ttest_ind(group1, group2)

print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.4f}")

# Conclusion
if p_value < 0.05:
    print("Conclusion: Reject Null Hypothesis (Significant difference found)")
else:
    print("Conclusion: Fail to Reject Null Hypothesis (No significant difference)")


import pandas as pd
from sklearn.linear_model import LinearRegression

# 1. Load Dataset (Commonly hosted URL)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Preg', 'Plas', 'Pres', 'Skin', 'Test', 'Mass', 'Pedi', 'Age', 'Outcome']
df = pd.read_csv(url, names=columns)

# 2. Select Features (X) and Target (y)
X = df[['Plas', 'Mass', 'Age']] # Example: Plasma Glucose, BMI, and Age
y = df['Outcome']

# 3. Perform Regression
model = LinearRegression().fit(X, y)

# 4. Output
print(f"Intercept: {model.intercept_:.4f}")
print(f"Coefficients: {model.coef_}")







import numpy as np
from scipy.stats import chi2_contingency

# Data from your image
aptitude = [85, 65, 50, 68, 87, 74, 65, 96, 68, 94, 73, 84, 85, 87, 91]
jobprof = [70, 90, 80, 89, 88, 86, 78, 67, 86, 90, 92, 94, 99, 93, 87]

# Create the contingency table
table = [aptitude, jobprof]

# Perform Chi-Square Test
chi2, p_value, dof, expected = chi2_contingency(table)

print(f"Chi-Square Statistic: {chi2:.4f}")
print(f"P-value: {p_value:.4f}")

# Conclusion (Alpha = 0.05)
if p_value < 0.05:
    print("Conclusion: Reject Null Hypothesis (Significant association exists)")
else:
    print("Conclusion: Fail to Reject Null Hypothesis (No significant association)")
