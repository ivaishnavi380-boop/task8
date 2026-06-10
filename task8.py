from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
from sklearn.metrics import accuracy_score

# Load Iris Dataset
iris = load_iris()

# Independent and Dependent Variables
X = iris.data
y = iris.target

# Train-Test Split (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# GaussianNB
gnb = GaussianNB()
gnb.fit(X_train, y_train)

y_pred_g = gnb.predict(X_test)

print("GaussianNB Accuracy:", accuracy_score(y_test, y_pred_g))

# BernoulliNB
X_binary = (X > X.mean()).astype(int)

X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    X_binary, y, test_size=0.20, random_state=42
)

bnb = BernoulliNB()
bnb.fit(X_train_b, y_train_b)

y_pred_b = bnb.predict(X_test_b)

print("BernoulliNB Accuracy:", accuracy_score(y_test_b, y_pred_b))

# MultinomialNB
mnb = MultinomialNB()
mnb.fit(X_train, y_train)

y_pred_m = mnb.predict(X_test)

print("MultinomialNB Accuracy:", accuracy_score(y_test, y_pred_m))