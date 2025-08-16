
# Versuch eines simplen SVM-Modells auf dem titanic Datensatz für Kaagle.
# Accuracy: 0.76555 mit model = SVC(kernel="linear", C=1). CV möglich für finetuning. Aber hier schon vollkommen ausreichend.


import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import os
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
import random
print("Aktuelles Arbeitsverzeichnis:", os.getcwd())

os.chdir("C:/Users/Florian/Desktop/daten")
titanic = pd.read_csv("./titanic/train.csv")

titanic.describe()

x = titanic.drop(columns= ["Name","Ticket","SibSp","Parch","Cabin"])
x = pd.get_dummies(data=x, columns=["Sex","Embarked"] ,dtype = int)



# # checken welche Variablen viel Aussagekraft geben:
# x_corr = x.corr(method="kendall")

# plt.figure(figsize=(15, 5))
# sns.heatmap(x_corr, cmap="Blues", annot=True)
# plt.show()


x = x.drop(columns="Survived") 


plt.scatter(x["Age"], x.index)
plt.show()

missing_indices = x['Age'].isna()
num_missing = missing_indices.sum()
random_ages = np.random.randint(20, 40, size=num_missing)
x.loc[missing_indices, 'Age'] = random_ages


y =  titanic.Survived

# SVM Model
x_train, x_test, y_train , y_test = train_test_split(x,y,test_size=0.4,stratify=y, random_state=12)
model = SVC(kernel="linear", C=1)



model.fit(x_train, y_train)

model.predict(x_test)

model.score(x_test,y_test)

test_titanic = pd.read_csv("./titanic/test.csv")


# Prediction auf Kaggle:

# Testdatensatz laden und aufarbeiten
predict_x = test_titanic.drop(columns= ["Name","Ticket","SibSp","Parch","Cabin"])
predict_x = pd.get_dummies(data=predict_x, columns=["Sex","Embarked"] ,dtype = int)

missing_indices2 = predict_x['Age'].isna()
num_missing2 = missing_indices2.sum()
random_ages2 = np.random.randint(20, 40, size=num_missing2)
predict_x.loc[missing_indices2, 'Age'] = random_ages2

median_fare = predict_x["Fare"].median()
predict_x["Fare"] = predict_x["Fare"].fillna(median_fare)

x.columns == predict_x.columns

# Model schätzen. hier wird das Model aus dem split genommen. Grund: etwa gleiche verteilung zwischen Training und Test:
model = SVC(kernel="linear", C=1)

model.fit(x,y)

prediction = model.predict(predict_x)

ergebnis_svm = pd.DataFrame(test_titanic.PassengerId)

ergebnis_svm["Survived"] = prediction


ergebnis_svm.to_csv("./titanic/submission_svm_2.0.csv", index=False)

x.head()