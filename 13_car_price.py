
from sklearn.linear_model import LinearRegression
import numpy as np

X = [[1],[2],[3],[4]]
y = [10000,15000,20000,25000]
model = LinearRegression()
model.fit(X,y)
print(model.predict([[5]]))
