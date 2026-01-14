from sklearn import linear_model
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

data = fetch_california_housing()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2)

reg = linear_model.LinearRegression()
reg.fit(X_train, y_train)
print("Training score:", reg.score(X_train, y_train))

print("Coefficients:", reg.coef_)
print("Intercept:", reg.intercept_)

preds = reg.predict(X_test)
reg.accuracy = reg.score(X_test, y_test)
print("Test score:", reg.accuracy)
mse = mean_squared_error(y_test, preds)
print("Mean Squared Error:", mse)