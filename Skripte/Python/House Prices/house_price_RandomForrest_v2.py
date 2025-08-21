######
# Nun geht es an die Verbesserungen der Daten aus dem House Prices Datensatz.
# Meine Überlegungen können aus dem Text file  "Variablen_house_prices.txt" entnommen werden. 
# Allerdings habe ich noch beim bearbeiten einige Variablen wieder gestrichen
# Next step: Mehr Variablen wieder hinzufügen aus dem Base-Pool um noch präziser zu sein.

# RandomForrestRegressor Score: 15814.06636
# Aktueller Rang 506 von 6037

# Das modell performt jedoch nicht sonderlich stark im rmse contest auf Kaggle. 
# Dort ist bislang der Gradientboost ohne sonderliche anpassung der Variablen am erfolgreichsten



import pandas as pd
import numpy as np
import os

os.chdir("C:/Users/Florian/Desktop/daten/home_price")



df = pd.read_csv("train.csv")
df2 = pd.read_csv("test.csv")


def Prepocessing_data(df):

    """
    Funktion zum Vorbereiten der Housing Daten, sodass alle Daten den gleichen Standard haben.
    """
    df = df.copy()


    ############################
    # Ordinale Variablen Mappen
    ############################


    ordinal_vars = {
    'LotShape': {'Reg': 4, 'IR1': 3, 'IR2': 2, 'IR3': 1},
    'LandContour': {'Lvl': 4, 'Bnk': 3, 'HLS': 2, 'Low': 1},
    'Utilities': {'AllPub': 4, 'NoSewr': 3, 'NoSeWa': 2, 'ELO': 1},
    'LandSlope': {'Gtl': 3, 'Mod': 2, 'Sev': 1},
    'BsmtExposure': {'Gd': 4, 'Av': 3, 'Mn': 2, 'No': 1, 'NA': 0},
    'BsmtFinType1': {'GLQ': 6, 'ALQ': 5, 'BLQ': 4, 'Rec': 3, 'LwQ': 2, 'Unf': 1, 'NA': 0},
    'BsmtFinType2': {'GLQ': 6, 'ALQ': 5, 'BLQ': 4, 'Rec': 3, 'LwQ': 2, 'Unf': 1, 'NA': 0},
    'HeatingQC': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1},
    'KitchenQual': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1},
    'Functional': {'Typ': 8, 'Min1': 7, 'Min2': 6, 'Mod': 5, 'Maj1': 4, 'Maj2': 3, 'Sev': 2, 'Sal': 1},
    'FireplaceQu': {'Ex': 6, 'Gd': 5, 'TA': 4, 'Fa': 3, 'Po': 2, 'NA': 0},
    'GarageFinish': {'Fin': 3, 'RFn': 2, 'Unf': 1, 'NA': 0},
    'GarageQual': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'NA': 0},
    'GarageCond': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'NA': 0},
    'PavedDrive': {'Y': 3, 'P': 2, 'N': 1},
    'PoolQC': {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'NA': 0},
    'Fence': {'GdPrv': 5, 'GdWo': 4, 'MnPrv': 3, 'MnWw': 2, 'NA': 0},
    'Street': {'Pave':2, 'Grvl':1},
    'Alley':{'Pave':3, 'Grvl':2, 'NA': 1},
    'ExterQual': {'Ex':5,'Gd':4,'TA':3,'Fa':2,'Po':1},
    'ExterCond': {'Ex':5,'Gd':4,'TA':3,'Fa':2,'Po':1},
    'BsmtQual': {'Ex':5,'Gd':4,'TA':3,'Fa':2,'Po':1,'NA':0},
    'BsmtCond': {'Ex':5,'Gd':4,'TA':3,'Fa':2,'Po':1,'NA':0}
    }

    for col, mapping in ordinal_vars.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
    
    # Sicherstellen, dass alle gemappten Spalten numerisch sind und keine NaNs haben
    for col in ordinal_vars.keys():
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    ############################
    # Dummy-Variablen
    ############################

    dummy_vars =["MSSubClass","MSZoning","LotConfig","Neighborhood",
                "Condition1","Condition2","BldgType","HouseStyle",
                "Exterior1st","Exterior2nd","Foundation","CentralAir",
                "Electrical","SaleType","SaleCondition",
                "Heating","GarageType","MiscFeature","RoofStyle","RoofMatl",
                "MasVnrType"
                ]

    df["Street_Alley"] = df["Street"] * df["Alley"]
    df["Overall_Qual_x_Cond"] = df["OverallQual"] * df["OverallCond"]
    df["Exter_Qual_x_Cond"] = df["ExterQual"] * df["ExterCond"]
    df["Bsmt_Qual_x_Cond"] = df["BsmtQual"] * df["BsmtCond"]
    df["Qual_Basement_area1"] = df["BsmtFinType1"] * df["BsmtFinSF1"]
    df["Qual_Basement_area2"] = df["BsmtFinType2"] * df["BsmtFinSF2"]
    df["Total_living_SF"] = df["TotalBsmtSF"] * df["GrLivArea"]
    df["low_quality_floor"] = df["LowQualFinSF"] / (df["1stFlrSF"] + df["2ndFlrSF"])
    df["Total_rooms"] = df["TotRmsAbvGrd"] + df["BedroomAbvGr"] + df["KitchenAbvGr"]
    df["Total_baths"] = (df["HalfBath"]/2 + df["FullBath"] + df["BsmtHalfBath"]/2 + df["BsmtFullBath"])
    df["Kitchen_x_Qual"] = df["KitchenAbvGr"] * df["KitchenQual"]
    df["Fireplaces_x_Qual"] = df["Fireplaces"] * df["FireplaceQu"]
    df["Garage_Qual_x_Cond"] = df["GarageQual"] * df["GarageCond"]
    df["YrSold_old"] = df["YrSold"] - df["YearBuilt"]
    df["last_renovation"] = df["YearRemodAdd"] - df["YearBuilt"]


    new_feature_names = ["Street_Alley","Overall_Qual_x_Cond","Exter_Qual_x_Cond",
                        "Bsmt_Qual_x_Cond","Qual_Basement_area1","Qual_Basement_area2",
                        "Total_living_SF","low_quality_floor","Total_rooms",
                        "Total_baths","Kitchen_x_Qual","Fireplaces_x_Qual","Garage_Qual_x_Cond",
                        "YrSold_old","last_renovation"
                        ]

    ############################
    # Variablen die behalten werden
    ############################

    keep_vars = ["LotFrontage","LotArea","YearBuilt","BsmtUnfSF",
                "WoodDeckSF","OpenPorchSF","EnclosedPorch","3SsnPorch",
                "ScreenPorch","MiscVal"
                ]


    ############################
    # Fertige Datensätze 
    ############################

    vars_in_new_df = list(ordinal_vars.keys()) + dummy_vars + new_feature_names + keep_vars

    df_prep = df[vars_in_new_df].copy()
    df_prep = pd.get_dummies(df_prep, columns=dummy_vars, prefix=dummy_vars, prefix_sep="_", dtype=int
    )

    # Letzte Überprüfung auf NaNs, um sicherzustellen, dass keine übrig bleiben
    df_prep = df_prep.fillna(0)

    return df_prep

d2_test = Prepocessing_data(df2)
d2_test.dtypes[d2_test.dtypes == "object"]

def fertige_data(df,df2):

    """ Nimmt einen Trainingsdatensatz (df1) und einen Testdatensatz (df2) und bereit sie für die house 
    price prediction auf.

    - Neue Features werden zusätzlich erstellt.

    """
    train_prepared = Prepocessing_data(df)
    test_prepared = Prepocessing_data(df2)

    train_prepared

    test_prepared = test_prepared.reindex(columns=train_prepared.columns, fill_value=0)

    # train_prepared.isna().values.any().sum()
    # test_prepared.isna().values.any().sum()
    # test_prepared.columns == train_prepared.columns

    return train_prepared, test_prepared

x_train , x_test = fertige_data(df,df2)



x = x_train.copy()
y = df["SalePrice"]

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

x.dtypes
train_x,test_x,train_y,test_y = train_test_split(x,y,test_size=0.3)

model = RandomForestRegressor()

param_grid ={"max_depth": [16,18,20],
            "n_estimators": [2000,3000],
}

gridsearch = GridSearchCV(model,param_grid,n_jobs=-1,verbose=3,scoring="neg_root_mean_squared_error", cv=4)
gridsearch.fit(train_x,train_y)

gridsearch.fit(x,y)

print(gridsearch.best_params_) #{'max_depth': 18,'n_estimators': 3000}

prediction = gridsearch.predict(x_test)

prediction = prediction

result = pd.DataFrame(df2["Id"])
result["SalePrice"] = prediction

result.to_csv("abgabe_house_prices_randomforrest_v2.csv", index=False)


