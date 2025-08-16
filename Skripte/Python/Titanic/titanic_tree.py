## fit von 0.7613 bei kaagle durch einfachen Tree

import numpy as np 
import pandas as pd 
from sklearn import tree 
import os
from sklearn.model_selection import train_test_split

print("Aktuelles Arbeitsverzeichnis:", os.getcwd())
os.chdir("C:/Users/Florian/Desktop/daten")



# Import data
train = pd.read_csv("./titanic/train.csv")

# Define x and target

# Drop Survived because its our target and drop Name because its most likely irrelevant. More important
# details such as Fare, Pclass, Sex and Age exist. we could check via regression if it even has impact. 
# Intuition says no, so I just drop it

train_x = train.drop(columns = ["Survived"])

# In order to actually use the data and get no error while we train and predict we need to one-hot-encode
# our data
train_x = train_x.fillna("Unknown")
train_x = pd.get_dummies(train_x, dtype = int)

# target 
train_y = train["Survived"]


# Modelselektion

results = []
test_größe = np.arange(0.2,0.5,0.1)

for i in test_größe:
    x_train, x_test, y_train, y_test = train_test_split(train_x, train_y, test_size= i, random_state=23)
    for depth in range(3,10):

        for min_split in range(2,5):
            
            for min_leaf in range(1,5):
                
                for min_weight in np.arange(0,0.5,0.1):
                    clf = tree.DecisionTreeClassifier(max_depth= depth, 
                                                    min_samples_split= min_split,
                                                    min_samples_leaf= min_leaf,
                                                    min_weight_fraction_leaf= min_weight)

                    y = clf.fit(x_train,y_train)

                    prediction = y.predict(x_test)


                    mse = sum((prediction - y_test)**2)
                    accuracy = np.mean(prediction == y_test)

                    results.append({
                        "test_size": i,
                        "mse": mse,
                        "depth": depth,
                        "min_split": min_split,
                        "min_leaf": min_leaf,
                        "min_weight":min_weight,
                        "accuracy": accuracy

                    })
results_df = pd.DataFrame(results)
results_df.head()

print(results_df.sort_values(by="accuracy", ascending=False).reset_index())


clf = tree.DecisionTreeClassifier(max_depth=9,
                                  min_samples_split=3,
                                  min_samples_leaf=1,
                                  min_weight_fraction_leaf= 0)


fit = clf.fit(x_train,y_train)



test = pd.read_csv("./titanic/test.csv")

train_cols = train_x.columns # damit test später die gleichen spalten wie train hat und kein error ausgelöst wird

test_x = test.drop(columns = "Name") 
test_x = test_x.fillna("Unknown")

test_x = pd.get_dummies(test_x, dtype=int)
test_x = test_x.reindex(columns = train_cols, fill_value=0)
prediction = fit.predict(test_x)



prediction_df = pd.DataFrame(test[["PassengerId"]])

prediction_df["Survived"] = prediction


prediction_df.head()

prediction_df.to_csv("./titanic/submission_tree.csv", index=False)


 
