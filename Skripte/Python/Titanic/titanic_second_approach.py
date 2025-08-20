# GradientBoostClassifier, RandomForrestClassifier und Support vector mit angepassten Daten:

# Score GradienBoost: 0.77751
# Score RandomForest: 0.78947
# Score SupportVector: 0.77751

import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
os.chdir("C:/Users/Florian/Desktop/daten/titanic")


## Was machen wir hier überhaupt:

# Wir verbessern die titanic Prognose indem wir die Variablen anpassen. Meine Gedanken sind folgende: Das Alter random zum bestimmen kann sehr ineffzient sein, 
# genauso wie der median oder der Mittelwert über alle Beobachtungen der Stichprobe, hier kann es passieren, dass ein Kind plötzlich 40 ist und ein Rentner plözlich 20 -> ineffizient.
# Also schauen wir uns die Namen an, finden Gemeinsamkeiten aller Namen wie etwa Titel und bilden über diese Titel den Mittelwert. Dies kann zwar immernoch zu verzerrungen führen, aber deutlich weniger.
# 
# Ticket kann ganz ignoriert werden, da es keinen Einfluss hat und Cabin könnte man mit integrieren. Cabin gibt Aufschluss darüber wo die Kabine liegt. Kabinen die näher an den Rettungsbooten 
# liegen habe tendeziell eine höhe Überlebenschance. Das Problem hier: Kaum dokumentation über Kabinen im Vergleich zu Menschen -> viele NAs + Würde man den Bauplan haben, 
# könnte man Distanzen von den Kabinen zu den Rettungsbooten berechnen mit der Intuition: Wer zuerst da ist, kann auch zuerst einsteigen. Ist natürlich recht vage.

# Siblings, Parents, Childen und Spouse könnten ebefalls noch recht interessant werden, da die Wahrscheinlichkeit zu überleben bei einer ganzen Familie wahscheinlich geringer sein wird. 
# Aber hier kann argumentiert werden, dass wenn es viele Familienangehörige gibt, vermutich die Familie auch reicher ist und aus dem Datensatz wissen wir durch die Korrelation aus Fare und  
# Survived, dass ein höherer gezahlter Betrag signifikant für das überleben ist. Also werden wir die Spalten einfach addieren und schauen was bei rum kommt.

trainings_daten = pd.read_csv("train.csv")



trainings_daten = trainings_daten.drop(columns=["Ticket","Cabin","PassengerId"])



y = trainings_daten["Survived"]


trainings_daten.head()

x = pd.DataFrame(trainings_daten.drop(columns="Survived"))

x["Sex"] = [0 if y == "male" else 1 for y in x["Sex"]]

x["Familysize"] = x["SibSp"] + x["Parch"] + 1 # +1 weil man selbst gehört ja auch zur Familie

x = x.drop(columns=["SibSp","Parch"])

x.head()


#kommen wir zum Alter:

namen = x["Name"]


titel = [n.split(",",1)[1].split(".",1)[0].split()[-1] for n in namen]


# trainings_daten = pd.get_dummies(trainings_daten, columns=["Sex","Embarked"], dtype=int)


print(titel) # Titel sind extrahiert.

x["Titel"] = titel


x["Titel"].unique()


einheitlliche_titel = {
    "Mlle": "Miss",
    "Mme": "Mrs",
    "Ms":"Miss",
    "Jonkheer": "Adel",
    "Sir": "Adel",
    "Don": "Adel",
    "Lady": "Adel",
    "Countess": "Adel",
    "Capt": "Militär",
    "Col": "Militär",
    "Major": "Militär"
}


x["Titel"] = x["Titel"].replace(einheitlliche_titel)
x["Titel"].unique()


durchschnittsalter = x.groupby("Titel")["Age"].mean().round()
print(round(durchschnittsalter))


x["Age"] = x["Age"].fillna(x["Titel"].map(durchschnittsalter))


x = x.drop(columns=["Name","Titel"])

x["Embarked"] = x["Embarked"].replace({"S":1,"C":2, "Q":3})

x.head()


x[x.isna().any(axis=1)] # 2 Embarked NAs. Hätte man natrülich umgehen können mit get_dummies. Hier ist mir das aber egal, da es nur zwei werte sind.

x["Embarked"] = x["Embarked"].fillna(x["Embarked"].median())




x_train , x_test, y_train , y_test = train_test_split(x,y,test_size=0.3,random_state=12)

model = RandomForestClassifier()

model.fit(x_train,y_train)
prediction = model.predict(x_test)

print("acccuracy:", accuracy_score(y_test, prediction))

param_grid = {"n_estimators": [10000],
              "max_depth": [4,5,6,7],
              "min_samples_split": [2,3,4],
              "min_samples_leaf": [1,2,3]
}


grid_search = GridSearchCV(
    estimator=RandomForestClassifier(), 
    param_grid=param_grid, 
    cv=4, 
    scoring="accuracy",
    n_jobs=-1)


grid_search.fit(x_train, y_train)


print(grid_search.best_params_) # {'max_depth': 5, 'min_samples_leaf': 2, 'min_samples_split': 3, 'n_estimators': 1000}
print("Beste Accuracy:", grid_search.best_score_) # 0.8266335814722912


test_datensatz_unfertig = pd.read_csv("test.csv")

# testdaten aufbereiten wie die normalen daten auch -> copy paste. 

test_datensatz_unfertig["Sex"] = [0 if y == "male" else 1 for y in test_datensatz_unfertig["Sex"]]
test_datensatz_unfertig["Familysize"] = test_datensatz_unfertig["SibSp"] + test_datensatz_unfertig["Parch"] + 1 # +1 weil man selbst gehört ja auch zur Familie
test_datensatz = test_datensatz_unfertig.drop(columns=["SibSp","Parch"])


names = test_datensatz["Name"]
titel = [n.split(",",1)[1].split(".",1)[0].split()[-1] for n in names]

einheitlliche_titel = {
    "Mlle": "Miss",
    "Mme": "Mrs",
    "Ms":"Miss",
    "Jonkheer": "Adel",
    "Sir": "Adel",
    "Don": "Adel",
    "Lady": "Adel",
    "Countess": "Adel",
    "Capt": "Militär",
    "Col": "Militär",
    "Major": "Militär"
}

test_datensatz["Titel"] = titel
test_datensatz["Titel"] = test_datensatz["Titel"].replace(einheitlliche_titel)
durchschnittsalter = test_datensatz.groupby("Titel")["Age"].mean().round()


test_datensatz["Age"] = test_datensatz["Age"].fillna(test_datensatz["Titel"].map(durchschnittsalter))
test_datensatz = test_datensatz.drop(columns=["Name","Titel"])
test_datensatz["Embarked"] = test_datensatz["Embarked"].replace({"S":1,"C":2, "Q":3})


test_datensatz[test_datensatz.isna().any(axis=1)]

test_datensatz = test_datensatz.drop(columns=["PassengerId","Cabin","Ticket"])



test_datensatz[test_datensatz.isna().any(axis=1)] # Fare hat noch ein Na -> hier nehme ich einfach den Median für pclass 3


fare_meadian = test_datensatz.groupby("Pclass")["Fare"].mean()
test_datensatz["Fare"] = test_datensatz["Fare"].fillna(test_datensatz["Pclass"].map(fare_meadian))


test_datensatz[test_datensatz.isna().any(axis=1)] # keine Nas mehr




# Finales schätzen

grid_search.fit(x,y)

prediction = grid_search.predict(test_datensatz)

print("Beste Accuracy:", grid_search.best_score_) # Beste Accuracy: 0.8372621500424191
print(grid_search.best_params_) # {'max_depth': 7, 'min_samples_leaf': 1, 'min_samples_split': 3, 'n_estimators': 1000}



results = pd.DataFrame(test_datensatz_unfertig["PassengerId"])

results["Survived"] = prediction
results.to_csv("randomforrest_titanic_predicition_2.0.csv", index=False)





# Vergleich mit GradientClassifier():

from sklearn.ensemble import GradientBoostingClassifier


# Hier kann ich aber leider nicht das gleiche ParamGrid nehmen, da die gefahr zum overfitten extrem hoch ist bei 10000 durchläufenn
param_grid2 = {"n_estimators": [100,200,500,1000,2000,3000],
              "learning_rate": [0.01,0.05]
}
grid_search2 = GridSearchCV(
    estimator=GradientBoostingClassifier(), 
    param_grid=param_grid2, 
    cv=4, 
    scoring="accuracy",
    n_jobs=-1)

grid_search2.fit(x,y)

prediction2 = grid_search2.predict(test_datensatz)

print("Beste Accuracy:", grid_search2.best_score_) # Beste Accuracy: 0.0.8350098977901669
print(grid_search2.best_params_) #{'learning_rate': 0.01, 'n_estimators': 1000}

results2 = pd.DataFrame(test_datensatz_unfertig["PassengerId"])

results2["Survived"] = prediction2

results2.to_csv("gradient_titanic_2.0.csv",index=False)



# Support Vector Machine

from sklearn.svm import SVC



from sklearn.preprocessing import StandardScaler


scaler = StandardScaler()

scaler.fit(x)
x_scaled = scaler.transform(x)
test_x = scaler.transform(test_datensatz)
svm_model  = SVC()

param_grid3 = {
    "kernel": ["linear", "rbf"],
    "C": np.arange(0.1,10,0.1),
    "gamma": ["scale", 0.1,0.2,0.3]
}

grid_search3 = GridSearchCV(svm_model, param_grid=param_grid3, cv=4, n_jobs=-1, verbose=3)

grid_search3.fit(x_scaled,y)
print(f"Best parameters: {grid_search3.best_params_}") #Best parameters: {'C': np.float64(2.8000000000000003), 'gamma': 0.2, 'kernel': 'rbf'}
print(f"Best cross-validation score: {grid_search3.best_score_}") # Best cross-validation score: 0.8361562234880621

prediction3 = grid_search3.predict(test_x)

results3 = pd.DataFrame(test_datensatz_unfertig["PassengerId"])

results3["Survived"] = prediction3

results3.to_csv("svm_titanic_2.0.csv",index=False)
