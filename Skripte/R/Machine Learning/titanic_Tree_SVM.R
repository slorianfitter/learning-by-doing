### Titanic datensatz Vergleich zu meinen SVM und Tree Versuchen mit Python nun hier in R

### Score Tree: 0.77990
### Score SVM: 0.78708

rm(list=ls())


setwd("C:/Users/Florian/Desktop/daten/titanic/")


train <- import("train.csv")


head(train,6)


# Unnötige Variablen sind folgende: Namen und Ticket

library(tidyverse)


train <- data.frame(
        Pclass = train$Pclass,
        Sex = train$Sex,
        Age = train$Age,
        SibSp = train$SibSp,
        Parch = train$Parch,
        Fare = train$Fare,
        S = train$Embarked == "S",
        Q = train$Embarked=="Q",
        C = train$Embarked == "C",
        Survived = train$Survived)

train$S <- ifelse(train$S== TRUE, 1,0)
train$C <- ifelse(train$C== TRUE, 1,0)
train$Q <- ifelse(train$Q== TRUE, 1,0)



train$Age <- ifelse(is.na(train$Age),mean(test$Age,na.rm = TRUE) , train$Age)
train$Fare[is.na(train$Fare)] <- median(train$Fare, na.rm=TRUE)


# wir können jetzt schätzen



set.seed(12)

n <- nrow(train)

te <- sample(1:n, size = n/3)
tr <- (1:n)[-te]

te <- train[te, c(1:10)]
tr <- train[tr,c(1:10)]

y_tr  <- tr[,10]
y_te <- te[,10]
titanic_tr <- data.frame(Pclass = tr$Pclass,
                         Sex = tr$Sex,
                         Age = tr$Age,
                         SibSp = tr$SibSp,
                         Parch = tr$Parch,
                         Fare = tr$Fare,
                         S = tr$S,
                         Q = tr$Q,
                         C = tr$C,
                         Survived = as.factor(y_tr)
                         )

titanic_te <- data.frame(Pclass = te$Pclass,
                         Sex = te$Sex,
                         Age = te$Age,
                         SibSp = te$SibSp,
                         Parch = te$Parch,
                         Fare = te$Fare,
                         S = te$S,
                         Q = te$Q,
                         C = te$C,
                         Survived = as.factor(y_te)
                         )

library(rpart)
library(rpart.plot)

pred_tree <- rpart(Survived ~. ,data=tr)

rpart.plot(pred_tree)


pred_y_tree <- predict(pred_tree, titanic_te)



pred_y_tree # lauter wilder werte. gibt die Überlebenschance an nicht das gewollte 1 oder 0:

pred_y_tree_richtig <- ifelse(pred_y_tree > 0.5,1,0)


# Nun auf den test datensatz anwenden 

test <- import("test.csv")



test$Age <- ifelse(is.na(test$Age), mean(test$Age,na.rm = TRUE), test$Age)
test$Fare[is.na(test$Fare)] <- median(test$Fare, na.rm=TRUE)

test1 <- data.frame(
  Pclass = test$Pclass,
  Sex = test$Sex,
  Age = test$Age,
  SibSp = test$SibSp,
  Parch = test$Parch,
  Fare = test$Fare,
  S = test$Embarked == "S",
  Q = test$Embarked=="Q",
  C = test$Embarked == "C"
)

test1$S <- ifelse(test1$S== TRUE, 1,0)
test1$C <- ifelse(test1$C== TRUE, 1,0)
test1$Q <- ifelse(test1$Q== TRUE, 1,0)



pred_tree_2 <- rpart(Survived ~. ,train)

rpart.plot(pred_tree_2)

prediction_final <- predict(pred_tree_2,test1)


prediction_final <- ifelse(prediction_final >0.5, 1,0)


df <- data.frame(PassengerId = test$PassengerId,
                 Survived = prediction_final)
export(df,"titanic_tree_r.csv")



### Ab hier kommt jetzt ein Support Vector Machine Modell


library(e1071)


# Trainieren Sie das SVM-Modell mit allen Variablen

# Aber hier müssen noch die NAs angepasst werden, da sonst error. 
# Das habe ich beim tree nicht gemacht, da auch er ohne funktioniert. 
# Gleich werde ich aber nocheinmal den tree schätzen mit den angepassten altern. 
# Deswegen werden 2 tree scores oben stehen


# Zeigt die gefundene Zeile an

colSums(is.na(test1))

svm_model <- svm(Survived ~ ., data = train, kernel = "radial")


prediction <- predict(svm_model, test1) # hier geht 1 datenpunnkt verloren warum?=
prediction <- ifelse(prediction > 0.5,1,0)

df2 <- data.frame(PassengerId = test$PassengerId,
                  Survived = prediction)

df2
export(df2,"titanic_svm_r.csv")

