import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

path = os.getcwd()

names = ['age','workclass','fnlwgt','education','education-num',
        'marital-status','occupation','relationship','race','sex',
        'capital-gain','capital-loss','hours-per-week','native-country', 'income']

df = pd.read_csv(path + '/Income_Classifier/adult.data', header=None, names=names,index_col=False)
df = df.dropna()

#Adding int columns for X and y
df['bool_sex'] = [1 if r=='White' else 0 for r in df['race'].str.strip()]
df['bool_income'] =  [1 if y == '>50K'else 0 for y in df['income'].str.strip()]

df.head()

#Split prediction variable and features
X = (df['bool_sex']).values.reshape(-1, 1) 
y = df['bool_income']

# X = (df['bool_sex']==1).values.reshape(-1, 1) 
# y = df['bool_income']==0

#Split test and training data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#X

model = LogisticRegression()
model.fit(X_train, y_train)
condition = X_test <1
X_test_filtered = X_test[condition]

# print(X_test<1 )
# print(X_test)

predictions = model.predict_proba((X_test ==0))
predictions

for element in predictions:
    print(element)

 #predictions = model.predict(X_test)  
  
accuracy = model.score(X_test, y_test)
print(f"Accuracy: {accuracy}")  