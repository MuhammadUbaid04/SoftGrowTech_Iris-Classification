# ===============================================
#      SIMPLE IRIS FLOWER CLASSIFICATION
# ===============================================

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# -----------------------------------------------
# 1. LOAD DATASET
# -----------------------------------------------

iris = load_iris()

# Convert dataset to a table (DataFrame)
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add species column
df["Species"] = iris.target


# -----------------------------------------------
# 2. DATA PREPROCESSING
# -----------------------------------------------

# Features (flower measurements)
X = df.drop("Species", axis=1)

# Target (flower species)
y = df["Species"]


# -----------------------------------------------
# 3. TRAIN MODEL
# -----------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = KNeighborsClassifier()

model.fit(X_train, y_train)


# -----------------------------------------------
# 4. EVALUATE MODEL
# -----------------------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy * 100, 2), "%")


# -----------------------------------------------
# 5. PREDICT FLOWER SPECIES
# -----------------------------------------------

print("\nEnter flower measurements:")

sepal_length = float(input("Sepal Length: "))
sepal_width = float(input("Sepal Width: "))
petal_length = float(input("Petal Length: "))
petal_width = float(input("Petal Width: "))

flower = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]],columns=["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
)

prediction = model.predict(flower)

species = iris.target_names[prediction[0]]

print("\nPredicted Flower Species:", species)