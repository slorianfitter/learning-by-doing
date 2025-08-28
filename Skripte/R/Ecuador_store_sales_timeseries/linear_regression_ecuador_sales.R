# WD aufräumen

rm(list=ls())

# Pakete laden 

library(tidyverse)
library(rio)
library(stargazer)
library(zoo)

# WD setzen

setwd("C:/Users/Florian/Desktop/daten/store_sales_ecuador/")


# Daten importieren

train <- import("train.csv")
test <- import("test.csv")
oil <- import("oil.csv")
stores <- import("stores.csv")
transactions <- import("transactions.csv")
holidays_events <- import("holidays_events.csv")



# Durchschnittliche Sales pro Kategorie über den Zeitraum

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


# Next Step: Öl preise Ploten und direkt vergleichen mit den Transactions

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



# Plot transactions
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


# Damit haben wir schon die Öl-preise und die Total Transactions geplottet. Auffällig wird: 
# Die Ölpreise haben keinen signifikianten Einfluss auf die Transaktionen. Muss aber nicht bedeuten, dass mehr konsumiert wird, 
# sondern nur das merh Transaktionen durchgeführt werden. Klassisch sehen wir auch einen Saisonalen Trend um das Neujahr. 
# Viele Feiertage. Viel Essen - Klassisch
# Im nächsten Schritt gruppieren wir die Einkäufe pro Kategorie um zu schauen ob sich dort etwas zeigt. 
# Eventuell der gleiche Trend wie bei den Transactions. Ist dem tatsächlich so, kann man überlegen, den Ölpreis ganz zu streichen



pdf("Verkaufsplots_nach_family.pdf", width = 8, height = 6)


for (item in family_unique) {
  data_subset <- subset(train, family == item)
  plot(data_subset$date, data_subset$sales, 
       main = paste("Verkäufe für", item), 
       ylab = "Verkäufe", 
       xlab = "Datum") 
}

dev.off()


# Die Plots zeigen klar einen Trend. Der Konsum nimmt nicht ab nur weil der Ölpreis fällt. Das ist erstmal gut.
# Ganz im Gegenteil, er nimmt in den meisten Fällen zu. 
# ABER: wir sehen für jede Kategorie grundsätzlich saisonale Trends und gleichzeitig habe sehr viele Kategorien auch lücken.
# Kann an Verkaufsstops oder Lieferengpässen liegen. Das macht das ganze aber nur ein wenig schwieriger, 
# weil die Lücken zumindest am Anfang der Timeseries sind und nicht am Ende und wir wollen ja die Zukunft predicten.




reg_test <- lm(sales ~. , data=train)

summary(reg_test) #0.541 = r2

prediction <- predict(reg_test, test)

prediction_angepasst <- ifelse(prediction <0, 0,prediction)

df <- data.frame("id"=test$id, "sales" = prediction_angepasst)


export(df, "linear_regression_ecuador_sales_prediction.csv")

# Dieses furchtbar einfache Modell bringt einen Score von: 2.48883



# Dann fangen wir mal an ordentlich zu modellieren.
# Der erste Schritt. Wir brauchen nicht alle Daten. Wir verwenden nur Daten ab 2016. 
# Alles andere verzerrt nur unnötig besonders wenn man die einzelnen Sales betrachtet


intersect(test$date, holidays_events$date) # 17402 Überschneidungen -> alle auf 0 setzen, Laden hat zu. Aber wir gehen noch weiter wir checken ob es ein landesweiter Feiertag ist

for (name in c("train", "oil", "holidays_events", "transactions", "test")) {
  df <- get(name)              
  df$date <- as.Date(df$date)
  assign(name, df)             
}

head(holidays_events)
head(stores)

intersect(holidays_events$locale_name, stores$city)

intersect(holidays_events$locale_name, stores$state)


national_holiday <- data.frame(
  date = holidays_events$date[holidays_events$locale == "National"],
  is_national = 1
)

regional_holiday <- data.frame(
  date = holidays_events$date[holidays_events$locale =="Regional"],
  is_regional = 1
)

local_holiday <- data.frame(
  date = holidays_events$date[holidays_events$locale == "Local"],
  is_locale = 1
)



holidays <- full_join(national_holiday, regional_holiday, by="date")
holidays <- full_join(holidays,local_holiday, by="date")
holidays
holidays[is.na(holidays)] <- 0

holidays <- holidays %>%
  group_by(date) %>%
  summarise(
    is_national = max(is_national, 0),
    is_regional = max(is_regional, 0),
    is_locale   = max(is_locale, 0)
  )

holidays <- as.data.frame(holidays)

holidays <- left_join(holidays, holidays_events, by="date")

holidays <- subset(holidays, select= -c(description,locale,type))

holidays


local_holidays <- holidays %>%
  filter(is_locale == 1 & locale_name != "Ecuador" & is_regional !=1 & is_national !=1) %>%
  select(date, city = locale_name)


local_holidays_join <- inner_join(local_holidays, stores, by=c("city"))

local_holidays_clean <- local_holidays_join %>% 
  distinct(store_nbr, date)
local_holidays_clean$holidays_local <- 1


regional_holidays <- holidays %>% 
  filter(is_regional == 1 & locale_name != "Ecuador") %>% 
  select(date, state = locale_name)

regional_holiday_join <- inner_join(regional_holidays, stores, by="state")

regional_holidays_clean <- regional_holiday_join %>% 
  distinct(date, store_nbr)

regional_holidays_clean$holidays_regional <- 1



national_holidays <- holidays %>% 
  filter(is_national == 1 & locale_name == "Ecuador") %>%
  distinct() %>% 
  select(date)

national_holidays$holidays_national <- 1


# Filtern für den relevanten Zeitraum:)
local_holidays_clean <- local_holidays_clean %>%
  filter(date <= as.Date("2017-08-15"))

regional_holidays_clean <- regional_holidays_clean %>%
  filter(date <= as.Date("2017-08-15"))

national_holidays <- national_holidays %>%
  filter(date <= as.Date("2017-08-15"))

range(oil$date)
range(train$date)

merged_train <- inner_join(train, oil, by="date")
merged_train <- left_join(merged_train, stores, by="store_nbr")

merged_train <- left_join(merged_train, local_holidays_clean[], by=c("store_nbr","date"))
merged_train <- left_join(merged_train, regional_holidays_clean, by=c("store_nbr","date"))
merged_train <- left_join(merged_train, national_holidays, by=c("date"))

merged_train$holidays_local[is.na(merged_train$holidays_local)] <- 0
merged_train$holidays_regional[is.na(merged_train$holidays_regional)] <- 0
merged_train$holidays_national[is.na(merged_train$holidays_national)] <- 0

which(is.na(merged_train))
nrow(merged_train)





x <- subset(merged_train,select =  -c(id,city,state))
x_relevant <- x[1566379:nrow(x),]            


reg_2 <- lm(sales ~. , data = x_relevant)



stargazer(reg_test, reg_2, type="text")

# Holiday_regional nicht signifikant -> schmeissen wir raus.

x_relevant <- subset(x_relevant, select= -holidays_regional)

nrow(x_relevant)

x_relevant <- left_join(x_relevant, transactions, by=c("store_nbr","date"))

x_relevant$transactions[is.na(x_relevant$transactions)] <- 0



reg_3 <- lm(sales ~. , data=x_relevant)


stargazer(reg_test, reg_2,reg_3,type="text")




x2 <- x_relevant %>%
  arrange(store_nbr, date) %>%
  group_by(store_nbr) %>%
  mutate(
    transactions_lag2 = lag(transactions, 2),
    transactions_lag3 = lag(transactions, 3),
    transactions_lag7 = lag(transactions, 7)
  ) %>%
  ungroup()

x2$transactions[is.na(x2$transactions)] <- 0
x2$transactions_lag2[is.na(x2$transactions_lag2)] <- 0
x2$transactions_lag3[is.na(x2$transactions_lag3)] <- 0
x2$transactions_lag7[is.na(x2$transactions_lag7)] <- 0

x2 <- as.data.frame(x2)


reg_4 <- lm(sales ~. , data=x2)

stargazer(reg_2,reg_3,reg_4, type="text")



# Tests:

set.seed(12)

n <- nrow(x2)

te <- sample(1:n, size = n/3)
tr <- (1:n)[-te]

sales_col <- which(names(x2) == "sales")

y_tr <- x2[tr, sales_col]   # Target speichern
y_te <- x2[te, sales_col]

x_tr <- x2[tr, -sales_col]  # Features ohne Target
x_te <- x2[te, -sales_col]


training_daten <- cbind(x_tr, "sales" = y_tr)

reg_test <- lm(sales ~., data=training_daten)

summary(reg_test)



prediction <- predict(reg_test, x_te)

prediction <- ifelse(prediction < 0, 0, prediction)


rmsle <- sqrt(mean((log1p(prediction) - log1p(y_te))^2))


rmsle # 2.075223


# Weiter geht es. wir haben schon eine Verbesserung




x2 <- x2 %>%
  mutate(
    day_of_week = as.factor(weekdays(date)),
    month = as.factor(format(date, "%m")),
    year = as.factor(format(date, "%Y"))
  )

library(zoo)
x2 <- x2 %>%
  group_by(store_nbr, family) %>%
  mutate(
    transactions_lag1 = lag(transactions, 1),
    transactions_rolling7 = rollmean(lag(transactions,1), 7, fill=NA)
  ) %>%
  ungroup()

x2$transactions[is.na(x2$transactions)] <- 0
x2$transactions_lag1[is.na(x2$transactions_lag1)] <- 0
x2$transactions_rolling7[is.na(x2$transactions_rolling7)] <- 0

names(x2)
which(is.na(x2))





x2$sales <- log1p(x2$sales)


reg_log <- lm(sales ~., data=x2)
summary(reg_log)
