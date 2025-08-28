### Lineare Regression für den Ecuador Store Sales Datensatz auf Kaggle.
### Ziel: geringerer Rooted Mean Squared Log Error.

### Score OLS: 0.80207 
### Score Lasso: 0.79272
# -> besser als das Lightgbm in Python Aber auch mehr Datenaufbereitung


rm(list=ls())

# Pakete laden 

library(tidyverse)
library(rio)
library(zoo)
library(glmnet)

# WD setzen

setwd("C:/Users/Florian/Desktop/daten/store_sales_ecuador/")


# Daten importieren

train_original <- import("train.csv")
test_original <- import("test.csv")
oil <- import("oil.csv")
stores <- import("stores.csv")
transactions <- import("transactions.csv")
holidays_events <- import("holidays_events.csv")


Pipeline <- function(train, test) {
  
  library(dplyr)
  library(zoo)
  
  # ----------------------
  # 1) Train & Test zusammenfügen
  # ----------------------
  train$is_test <- FALSE
  test$is_test <- TRUE
  test$sales <- NA
  
  full_data <- bind_rows(train, test)
  
  # ----------------------
  # 2) Preprocessing
  # ----------------------
  full_data$date <- as.Date(full_data$date)
  oil$date <- as.Date(oil$date)
  oil <- oil %>% fill(dcoilwtico, .direction = "up")
  holidays_events$date <- as.Date(holidays_events$date)
  transactions$date <- as.Date(transactions$date)
  
  # Merge Oil & Stores & Transactions
  full_data <- full_data %>%
    left_join(oil, by = "date") %>%
    left_join(stores, by = "store_nbr") %>%
    left_join(transactions, by = c("store_nbr", "date"))
  
  # Für Testdaten: transactions NA setzen, damit interpoliert werden kann
  full_data$transactions[full_data$is_test] <- NA
  
  # ----------------------
  # 3) Feiertage
  # ----------------------
  national_holiday <- data.frame(date = holidays_events$date[holidays_events$locale=="National"], is_national=1)
  regional_holiday <- data.frame(date = holidays_events$date[holidays_events$locale=="Regional"], is_regional=1)
  local_holiday <- data.frame(date = holidays_events$date[holidays_events$locale=="Local"], is_locale=1)
  
  holidays <- full_join(national_holiday, regional_holiday, by="date") %>%
    full_join(local_holiday, by="date")
  holidays[is.na(holidays)] <- 0
  
  holidays <- holidays %>%
    group_by(date) %>%
    summarise(
      is_national = max(is_national,0),
      is_regional = max(is_regional,0),
      is_locale   = max(is_locale,0)
    ) %>%
    ungroup()
  
  holidays <- left_join(holidays, holidays_events, by="date") %>%
    select(-description, -locale, -type)
  
  # Map Feiertage auf Stores
  local_holidays_clean <- holidays %>%
    filter(is_locale==1 & locale_name!="Ecuador" & is_regional!=1 & is_national!=1) %>%
    select(date, city=locale_name) %>%
    inner_join(stores, by="city") %>%
    distinct(store_nbr, date) %>%
    mutate(holidays_local=1)
  
  regional_holidays_clean <- holidays %>%
    filter(is_regional==1 & locale_name!="Ecuador") %>%
    select(date, state=locale_name) %>%
    inner_join(stores, by="state") %>%
    distinct(store_nbr, date) %>%
    mutate(holidays_regional=1)
  
  national_holidays_clean <- holidays %>%
    filter(is_national==1 & locale_name=="Ecuador") %>%
    distinct() %>%
    select(date) %>%
    mutate(holidays_national=1)
  
  full_data <- full_data %>%
    left_join(local_holidays_clean, by=c("store_nbr","date")) %>%
    left_join(regional_holidays_clean, by=c("store_nbr","date")) %>%
    left_join(national_holidays_clean, by="date")
  
  full_data$holidays_local[is.na(full_data$holidays_local)] <- 0
  full_data$holidays_regional[is.na(full_data$holidays_regional)] <- 0
  full_data$holidays_national[is.na(full_data$holidays_national)] <- 0
  
  # ----------------------
  # 4) Feature Engineering
  # ----------------------
  
  full_data <- full_data %>%
    arrange(store_nbr, date) %>%
    group_by(store_nbr) %>%
    mutate(
      # Interpolation für Testdaten
      transactions = zoo::na.approx(transactions, na.rm = FALSE, rule=2),
      day_of_week = as.factor(weekdays(date)),
      month = as.factor(format(date,"%m")),
      year  = as.factor(format(date,"%Y")),
      transactions_lag1 = lag(transactions,1),
      transactions_lag2 = lag(transactions,2),
      transactions_lag3 = lag(transactions,3),
      transactions_lag7 = lag(transactions,7),
      transactions_rolling7 = zoo::rollmean(lag(transactions,1), 7, fill=NA, align="right")
    ) %>%
    ungroup()
  
  # NA für Lags / Rollings mit 0 füllen
  full_data[is.na(full_data)] <- 0
  
  # Log1p nur bei Trainingsdaten
  full_data$sales <- ifelse(full_data$is_test, NA, log1p(full_data$sales))
  # ----------------------
  # 5) Split zurück in Train/Test
  # ----------------------
  train_ready <- full_data %>% 
    filter(!is_test) %>% 
    select(-is_test)
  
  test_ready  <- full_data %>%
    filter(is_test)  %>%
    select(-is_test, -sales)
  
  return(list(train=train_ready, test=test_ready))
}



#---------------------
# Durchschnittliche Sales pro Kategorie über den Zeitraum
#---------------------

family_unique = unique(train$family)
family_unique
item_mean_sales = numeric()

for (item in family_unique){
  item_mean_sales[item] <- mean(train$sales[train$family == item])
}

print(round(item_mean_sales,2))

par(mar = c(11, 5, 5, 3)) 
barplot(
  sort(item_mean_sales,decreasing = TRUE),
  main = "Durchschnittlicher Sales pro Family",
  las = 2,
  cex.axis = 1,
  cex.names = 0.7,
  # dreht die Labels für bessere Lesbarkeit
  col = "Skyblue",
  ylim= c(0,5000)
)

# Achtung: Mean Sales pro Tag über den gesamten Zeitraum über alle Stores. Da sind auch Tage bei, an denen geschlossen war.
# Das ganze ist aber gar nicht schlimm sondern wichtig und richtig. Wir wollen ja die 
# benötigten Ressourcen vorhersagen und an einem geschlossenen Tag brauchen wir nun einmal keine Ware.



#---------------------
# Öl preise Ploten und direkt vergleichen mit den Transactions
#---------------------
transactions_per_day_per_store <- transactions %>%
  group_by(date) %>%
  summarise(
    total_transactions = sum(transactions)
  )
transactions_per_day_per_store


oil <- oil %>% 
  fill(dcoilwtico, .direction ="up")


par(mfrow = c(2,1),
    mar=c(5,3,3,2)) 



plot(transactions_per_day_per_store$date, transactions_per_day_per_store$total_transactions,col="grey",
     xlab="Jahr",ylab="Total", main="Transaktionen über den Gesamten Zeitraum")

transactions_per_day_per_store$date <- as.numeric(transactions_per_day_per_store$date)
loess_transactions <- loess(transactions_per_day_per_store$total_transactions ~ transactions_per_day_per_store$date, 
                            span=0.05)
lines(transactions_per_day_per_store$date, predict(loess_transactions), col = "red", lwd = 2)


# Plot Oil
plot(oil, type="l", col="blue", xlab="Jahr", ylab="Preis in Dollar", main= "Öl Preis Entwicklung")

oil$date <- as.numeric(oil$date)
loess_oil <- loess(oil$dcoilwtico ~ oil$date, span = 0.3)
lines(oil$date, predict(loess_oil), col = "red", lwd = 2)


pdf("Verkaufsplots_nach_family.pdf", width = 8, height = 6)


for (item in family_unique) {
  data_subset <- subset(train, family == item)
  plot(data_subset$date, data_subset$sales, 
       main = paste("Verkäufe für", item), 
       ylab = "Verkäufe", 
       xlab = "Datum") 
}

dev.off()


#----------------
# Model schätzen
#----------------


df <- Pipeline(train_original,test_original)

train<- as.data.frame(df$train)
train  <- train %>% 
  arrange(date, id) 

test <- as.data.frame(df$test)
test <- test %>%
  arrange(date, id) 

train <- train %>% filter(date >= as.Date("2016-06-01")) # Ab 2016-06-01 
                                                         # für noch genauere Wert hier gerne mit rumspielen



final_model <- lm(sales ~. ,data=train)
summary(final_model)




prediction <- predict(final_model, test)
prediction <- expm1(prediction) 


prediction_angepasst <- ifelse(prediction <0, 0,prediction)

df <- data.frame("id"=test_original$id, "sales" = prediction_angepasst)


export(df, "linear_regression_ecuador_sales_prediction.csv")



###  Lasso

x_train <- model.matrix(sales ~ ., data=train)[,-1]  # Drop Intercept
y_train <- train$sales

# Lasso-Modell trainieren

lasso_model <- glmnet(x_train, y_train, alpha=1)  # Lasso


x_test <- model.matrix(~ ., data=test)[,-1]  # Drop Intercept

# Vorhersage

prediction_lasso <- predict(lasso_model, newx = x_test, s = 0.01)
prediction_lasso <- expm1(prediction_lasso)  # zurücktransformieren
prediction_lasso <- ifelse(prediction_lasso < 0, 0, prediction_lasso)

# Submission

df_lasso <- data.frame(
  id = test_original$id,
  sales = as.vector(prediction_lasso)
  )

export(df_lasso, "lasso_ecuador_sales_prediction.csv")

head(df_lasso)
