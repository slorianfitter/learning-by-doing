# Score: 16673.88507 -> mean_absolute_error

import pandas as pd
import numpy as np
import os

os.chdir("C:/Users/Florian/Desktop/daten/home_price")

daten = pd.read_csv("train.csv")

daten = daten.fillna(daten.median(numeric_only=True))
daten = daten.fillna("none")

daten["BsmtQual"].unique()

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

encoder = OrdinalEncoder(categories= categories, handle_unknown="use_encoded_value", unknown_value=-1)

daten[ordinal_variables] = encoder.fit_transform(daten[ordinal_variables])


object_columns = daten.select_dtypes(include="object").columns

daten = pd.get_dummies(daten, columns= object_columns)
daten.isna().values.any() # np.False_




correlation = daten.corr()
geordnet_corr = correlation["SalePrice"].sort_values(ascending=False)


import matplotlib.pyplot as plt
plt.figure(figsize=(10,10))
plt.bar([x for x in range(0,226)],geordnet_corr)
plt.show()



y = np.log(daten["SalePrice"])
x = daten.drop(columns="SalePrice")

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2)




from sklearn.ensemble import RandomForestRegressor

model_randomTree = RandomForestRegressor(random_state=12)
model_randomTree.fit(x_train,y_train)



prediction_y = model_randomTree.predict(x_test)



from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from math import sqrt

rsme = sqrt(mean_squared_error(prediction_y, y_test))
print("rsme:",rsme)
print("r2:", r2_score(prediction_y,y_test))
print("error",mean_absolute_error(prediction_y,y_test))


param_grid = {"n_estimators": [100,200,300],
              "max_depth": [5,10,20],
              "min_samples_split": [2,5,10],
              "min_samples_leaf": [1,2,3]
              }


from sklearn.model_selection import GridSearchCV

forest_gsv = GridSearchCV(model_randomTree,param_grid= param_grid,cv=4, scoring="neg_root_mean_squared_error",n_jobs=-1)
forest_gsv.fit(x_train,y_train)

y_pred_gsv = forest_gsv.predict(x_test)

print("rsme:",sqrt(mean_squared_error(y_pred_gsv, y_test)))
print("r2:", r2_score(y_pred_gsv,y_test))
print("error",mean_absolute_error(y_pred_gsv,y_test))


test_x = pd.read_csv("test.csv")
test_x = test_x.fillna(test_x.median(numeric_only=True))
test_x = test_x.fillna("none")


test_x[ordinal_variables] = encoder.transform(test_x[ordinal_variables])
test_x = pd.get_dummies(test_x, columns= object_columns)

x_cols = x.columns
test_x = test_x.reindex(columns = x_cols, fill_value=0)

forest_gsv = GridSearchCV(model_randomTree,param_grid= param_grid,cv=4, scoring="neg_root_mean_squared_error",n_jobs=-1)
forest_gsv.fit(x,y)

y_pred_gsv = forest_gsv.predict(test_x)

y_pred_gsv = np.exp(y_pred_gsv)

results = pd.DataFrame(test_x["Id"])
results["SalePrice"] = y_pred_gsv

results.head()


results.to_csv("prediction_house_price_random_forrest.csv", index=False)