## Erster Versuch im Kaggle house price Wettbewerb. 
## Benutzung von Lasso mit allen Variablen.
## Score: 17400.00455 
## Im nächsten Schritt werden Variablen angepasst und Variablen gestrichen. eventuell sogar ein anderes Modell getestet.



import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

os.getcwd()
os.chdir("C:/Users/Florian/Desktop/daten/home_price")


## Import der Daten + erste Übersicht.

daten = pd.read_csv("./train.csv")

daten.info() #81 spalten. index 80 ist target mit "SalePrice" # viele objecttypes -> one-hot-encoden, viele fehlende Werte
daten["MSZoning"].unique() # viele Ausprägungen für jedes Object-type 

# Erste Intuition. Unfassbar viele Conditions -> Regelung mit Dummies. Die Schätzung wird extrem viele Parameter haben. Wir gehen also hier mit einem 
# Shrinkage rein -> Lasso regression auf Preise kann sinnvoll sein.

from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split


y = daten["SalePrice"] # Zielvariable

# plt.scatter(range(len(y)),sorted(y))
# plt.show()

x = daten.drop(columns="SalePrice") # prädiktoren

# x.isna().values.any() #np.True_

# Welche Variablen haben Nas
# missing = x.isna().sum()
# missing = missing[missing > 0]
# print(missing)

# missing_info = pd.DataFrame({
#     "missing value": missing,
#     "dtype": x.dtypes[missing.index]
# })
# print(missing_info)


# float_missing_info = missing_info[missing_info["dtype"]== float]

# object_missing_info = missing_info[missing_info["dtype"]== object]


# print(float_missing_info) # LotFrontage, MasVnrArea, GarageYrBlt

# print(object_missing_info)

# Die floater werden mit den Medians aufgefüllt. zunaächst aber erstmal checken wie viele Daten da sind. bei mehr als 1100 wird der median verwendet.
# wenn weniger als 900 vorhanden sind, zufallsziehung von floater zwischen min und max.

# print(x["LotFrontage"].isna().sum()) #259 Nas
# print(x["MasVnrArea"].isna().sum()) #8 Nas
# print(x["GarageYrBlt"].isna().sum()) # 81 Nas



# plt.scatter(x["LotFrontage"], y)
# plt.show()

x = x.fillna(x.median(numeric_only=True)) # check mit missing ergibt keine fehlenden Werte für numerics

x = x.fillna("none")

# keine NAs mehr im Datensatz

# Wir haben zwar keine Nas mehr Aber folgendes Problem besteht noch. Es handelt sich hier um Hausdaten. 
# Sprich es gibt Ordinalität in sämtlichen Aspketen hier hilft uns die Describtion der Variablen.
# bessere features beeinflussen Preis womöglich enorm

#Genau genommen kann hier aus fast jeder Variable eine ordinale gemacht werden 
# und zusätzlich kann auch noch die variable mehrmals gesplitet werden um noch mehr ordinalität reinzubringen. 
# "Fence" als Beipsiel müsste auf zwei variablen aufgeteilt werden
# Ich beschränke mich hier an der Stelle auf folgende 24 variablen, da sie Transivität unterstützen:

ordinal_variables = [
                    "Street","Alley","LotShape","LandContour",
                    "Utilities","LandSlope",
                    "OverallQual",
                    "OverallCond", "ExterQual","ExterCond",
                    "BsmtQual","BsmtCond", "BsmtExposure",
                    "BsmtFinType1",
                    "BsmtFinType2","HeatingQC","KitchenQual","Functional",
                    "FireplaceQu","GarageFinish","GarageQual","GarageCond",
                    "PavedDrive","PoolQC"
                     ]

# Vorgehen: Alle strings in ints umwandeln und dann können wir eine Rangordnung schaffen.

x[ordinal_variables]
from sklearn.preprocessing import OrdinalEncoder

categories = [
    ["none","Grvl","Pave"],                                 #Street
    ["none","Grvl","Pave"],                                 #Alley
    ["IR3","IR2","IR1","Reg"],                              #LotShape
    ["Low","HLS","Bnk","Lvl"],                              #LandContour
    ["ELO","NoSeWa","NoSeWr","AllPub"],                     #Utilities
    ["Sev","Mod","Gtl"],                                    #LandSlope
    list(range(1,11)),                                      #OverallQual
    list(range(1,11)),                                      #OverallCond
    ["Po","Fa","TA","Gd","Ex"],                             #ExterQual
    ["Po","Fa","TA","Gd","Ex"],                             #ExterCond
    ["none","Po","Fa","TA","Gd","Ex"],                      #BsmtQual
    ["none","Po","Fa","TA","Gd","Ex"],                      #BsmtCond
    ["none", "No","Mn","Av","Gd"],                          #BsmtExposure
    ["none","Unf","LwQ","Rec","BLQ","ALQ","GLQ"],           #BsmtFinType1
    ["none","Unf","LwQ","Rec","BLQ","ALQ","GLQ"],           #BsmtFinType2
    ["Po","Fa","TA","Gd","Ex"],                             #HeatingQC
    ["Po","Fa","TA","Gd","Ex"],                             #KitchenQual
    ["Sal","Sev","Maj2","Maj1","Mod","Min2","Min1","Typ"],  #Functional
    ["none", "Po","Fa","TA","Gd","Ex"],                     #FireplaceQu
    ["none","Unf","RFn","Fin"],                             #GarageFinish   
    ["none","Po","Fa","TA","Gd","Ex"],                      #GarageQual
    ["none","Po","Fa","TA","Gd","Ex"],                      #GarageCond
    ["N","P","Y"],                                          #PavedDrive
    ["none","Fa","TA","Gd","Ex"],                           #PoolQC
]


encoder = OrdinalEncoder(categories=categories, handle_unknown="use_encoded_value",unknown_value=-1)
x[ordinal_variables] = encoder.fit_transform(x[ordinal_variables])




# Ordinalität hergestellt.Bevor das Modell geschätzt werden kann müssen wir uns noch um die anderen Objecttypes kümmern.

object_cols = x.select_dtypes(include='object').columns

x = pd.get_dummies(x,columns=object_cols)

## Schätzung des Modells
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.5,random_state=1234) # test datensatz ist gleich groß also 50/50 sinnvoll

# Optimales Alpha bestimmen



reg = Lasso()
reg.fit(x_train,y_train)

score = reg.score(x_test,y_test)

from sklearn.model_selection import GridSearchCV

param = {"alpha": [0,1,3,10,100,150,170,200]}
lasso_cv = GridSearchCV(reg,param_grid= param)

lasso_cv.fit(x_train,y_train)

lasso_cv.best_estimator_ # alpha von 100 scheint ein guter fit zu sein


# wir berechnen jetzt den mse zwischen trainings und test daten um sicherzugehen. gleichzeitig schauen wir uns den r2 score an 

from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error

reg = Lasso(alpha= 200)
reg.fit(x_train,y_train)

y_pred = reg.predict(x_test) #logarithmiert

r2_score(y_test,y_pred) #0.8329895605425479
mse = mean_squared_error(y_test,y_pred) # 868155818.9978566

sum((y_test - y_pred)**2)/len(y_test) #868155818.9978567


from math import sqrt
sqrt(mse) #29464.48402734819



# Jetzt kommt der Test

test = pd.read_csv("./test.csv")

# Nochmal die testdaten anpassen an das Modell:

test_x = test.fillna(test.median(numeric_only=True)) 
test_x = test_x.fillna("none")
# Prüft, ob es irgendwo in den Spalten einen String "nan" gibt
test_x[ordinal_variables] = encoder.transform(test_x[ordinal_variables])

# Ordinalität hergestellt.Bevor das Modell geschätzt werden kann müssen wir uns noch um die anderen Objecttypes kümmern.

object_cols = test_x.select_dtypes(include='object').columns


test_x = pd.get_dummies(test_x,columns=object_cols)


reg.fit(x,y)

train_cols = x.columns
test_x = test_x.reindex(columns = train_cols, fill_value=0)
prediction = reg.predict(test_x)

prediction


submission = pd.DataFrame(test["Id"])

submission["SalePrice"] = prediction

submission.to_csv("./abgabe_1.0.csv",index=False)