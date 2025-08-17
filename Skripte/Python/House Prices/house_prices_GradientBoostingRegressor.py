# Gradient Boosting mit den gleichen Variablen und Anpassungen wie der DecisionTreeRegressor.
# Im Vergleich zu Lasso werden hier aber die Preise logarithmiert.

# Score: 16147.60463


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


y = np.log(daten["SalePrice"])
x = daten.drop(columns="SalePrice")


from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3)


from sklearn.ensemble import GradientBoostingRegressor

model = GradientBoostingRegressor(random_state=12) 

model.fit(x_train,y_train)

prediction = model.predict(x_test)


from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from math import sqrt

print("rmse:", sqrt(mean_squared_error(prediction,y_test)),"\nr2:", r2_score(prediction,y_test), "\nmae:", mean_absolute_error(prediction,y_test))


from sklearn.model_selection import GridSearchCV

param_grid = {"n_estimators": [1000],
              "max_depth": [4,5,6],
              "learning_rate": [0.01,0.05,0.1]
              }

gradient_gsv = GridSearchCV(model,param_grid= param_grid,cv=4, scoring="neg_root_mean_squared_error",n_jobs=-1)
gradient_gsv.fit(x_train,y_train)

y_pred_gsv = gradient_gsv.predict(x_test)


print("rmse:", sqrt(mean_squared_error(y_pred_gsv,y_test)),"\nr2:", r2_score(y_pred_gsv,y_test), "\nmae:", mean_absolute_error(y_pred_gsv,y_test))

# Vorher

# rmse: 0.12296251340712229 
# r2: 0.895483844526246
# mae: 0.0861902727181679


test_x = pd.read_csv("test.csv")
test_x = test_x.fillna(test_x.median(numeric_only=True))
test_x = test_x.fillna("none")


test_x[ordinal_variables] = encoder.transform(test_x[ordinal_variables])
test_x = pd.get_dummies(test_x, columns= object_columns)

x_cols = x.columns
test_x = test_x.reindex(columns = x_cols, fill_value=0)



param_grid = {"n_estimators": [2000],
              "max_depth": [4,5,6],
              "learning_rate": [0.01,0.05,0.1]
              }

gradient_gsv_final = GridSearchCV(model,param_grid= param_grid,cv=4, scoring="neg_root_mean_squared_error",n_jobs=-1)
gradient_gsv_final.fit(x,y)

prediction_test = gradient_gsv_final.predict(test_x)


prediction_test_final = np.exp(prediction_test)


result = pd.DataFrame(test_x["Id"])

result["SalePrice"] = prediction_test_final

result.to_csv("gradient_boosting_house_price_results.csv", index=False)