import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression



X = np.array([2, 10, 4, 20, 8, 12, 22]).reshape(-1, 1)

y = np.array([30000, 95000, 45000, 178000, 84000, 120000, 200000])

model = LinearRegression()
model.fit(X, y)

years_test = np.array([[15]])
prediction = model.predict(years_test)
print(f"Predicted Salary for 15 years: ${prediction[0]:.2f}")

plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.title('Salary vs Experience')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.legend()
plt.show()


import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Data
X = np.array([151, 174, 138, 186, 128, 136, 179, 163, 152]).reshape(-1, 1)
y = np.array([63, 81, 56, 91, 47, 57, 76, 72, 62])

# 2. Train
model = LinearRegression().fit(X, y)

# 3. Simple Output
result = model.predict([[170]])
print(f"Predicted Weight: {result[0]:.2f} kg")

plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.title('Salary vs Experience')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.legend()
plt.show()




import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression

# 1. Load the built-in Iris dataset
iris = load_iris()


# 2. Extract Petal Length (X) and Petal Width (y)
# Petal length is index 2, Petal width is index 3
X = iris.data[:, 2].reshape(-1, 1)
y = iris.data[:, 3]

# 3. Train the model
model = LinearRegression().fit(X, y)

# 4. Show the Output
# Predicting for a sample Petal Length of 5.0
prediction = model.predict([[5.0]])
print(f"Predicted Petal Width: {prediction[0]:.2f}")





import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. Load Data
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
df = df.dropna(subset=['Age']) # Load and drop missing ages

# 2. Prep Data (Convert Sex to 0 and 1)
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
X = df[['Pclass', 'Sex', 'Age']]
y = df['Survived']

# 3. Perform Decision Tree
model = DecisionTreeClassifier(max_depth=3).fit(X, y)

# 4. Show the Graph
plt.figure(figsize=(15, 8))
plot_tree(model, feature_names=['Pclass', 'Sex', 'Age'], class_names=['Died', 'Survived'], filled=True)
plt.show()
