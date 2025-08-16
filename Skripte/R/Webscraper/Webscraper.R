# Pakete laden
library(rvest)
library(dplyr)
library(rio)
library(openxlsx)
library(chromote)
library(stringr)
library(tidyverse)
library(maps)
library(tidygeocoder)
library(plotly)

# WICHTIG!
# Fehlerrate aber nicht durch das Skript selbst sondern durch teils uneinheitliche Jobbeschreibungen.
# Es fehlen dann die benötigten skills 


# Grundsätzlich laut robots.txt scraping nicht cool. AGB erlaubt scrapping für eigene Nutzung 
# -> Delay einbauen um Server nicht zu überlasten


# StepStone Suchergebnisseite  -> manuelle Suche 

url <- "https://www.stepstone.de/jobs/praktikum-data?"

scraper <- function(url, pages) {
  
  ## Starte den Headlessbrowser
  chrome_sess <- ChromoteSession$new()
  
  ## Debuging
  debug_mode <- TRUE
  if (debug_mode)
    chrome_sess$view()
  
  job_titles <- c()
  company_names <- c()
  all_locations <- c()
  all_links <- c()
  
  for (i in 1:pages) {
    new_url <-  paste0(url, "page=", i,"sort=2&action=sort_publish")
    page <- read_html(new_url)
    
    
    ## Alle Jobdaten von Vorschau extrahieren 
    
    job_articles <- page %>% html_elements("article[id^='job-item']")
    if (length(job_articles) == 0) {
      message(paste("Keine weiteren Ergebnisse auf Seite", i, "- Scraper bricht ab."))
      break
    }
    
    job_title <- job_articles %>% #
      html_element("div.res-ewgtgq") %>%
      html_text()
    
    company_name <- job_articles %>%
      html_element("span") %>%
      html_text()
    
    company_location <- job_articles %>%
      html_element("span[data-at='job-item-location']") %>%
      html_text()
    
    url_jobangebote_unfertig <- job_articles %>%
      html_element("h2") %>%
      html_element("a") %>%
      html_attr("href")
    
    links_fertig <- paste0("https://www.stepstone.de", url_jobangebote_unfertig)
    
    job_titles <- c(job_titles, job_title)
    company_names <- c(company_names, company_name)
    all_locations <- c(all_locations, company_location)
    all_links <- c(all_links, links_fertig)
    
    Sys.sleep(runif(1,2,4))
  }
  
  task <- character(length(all_links))
  skills <- character(length(all_links))
  
  ## Nun die details extrahieren. Hier mit Headlessbrowser, der sich als "Recruiter" ausgibt um auf die Details zuzugreifen
  
  for (i in 1:length(all_links)) {
    
    chrome_sess$Page$navigate(all_links[i])
    Sys.sleep(runif(1, 2, 4))
    
    ## Cookies akzeptieren
    
    chrome_sess$Runtime$evaluate('document.querySelector("#ccmgt_explicit_accept").click()')
    Sys.sleep(2)
    
    
    chrome_sess$Runtime$evaluate(
      'document.querySelector("#modal-wrapper-id > div > div.login-registration-provider-nwrj7r > div > div > div.login-registration-provider-1xno7gx > div > button > span > span").click()'
    )
    
    Sys.sleep(2)
    page <- chrome_sess$Runtime$evaluate('document.documentElement.outerHTML')$result$value
    
    ## extrahiere die Requirements und Aufgaben 
    
    skills[i] <- read_html(page) %>%
      html_element('[data-at="section-text-profile"]') %>%
      html_element('[data-at="section-text-profile-content"]') %>%
      html_text()
    
    ## extrahiere die Aufgaben und bearbeite sie direkt
    task[i] <- read_html(page) %>%
      html_element('[data-at="section-text-description"]') %>%
      html_element('[data-at="rebranded-version"]') %>%
      html_text()  %>%  
      str_replace_all("\r", " ") %>%
      str_replace_all("\n", " ") %>% 
      str_replace_all("ÜBER UNS", "") %>% 
      str_replace_all("Deine Aufgaben", "") %>% 
      str_replace_all("Tasks", "")
      
    Sys.sleep(runif(1, 2, 4))
  }
  
  ## Kleine Datenaufbereitung für übersichtlichere Requirements. Fokus liegt hier auf den Softwareskills
  
  python <- str_extract(skills, pattern =  "Python")
  python[is.na(python)] <- ""
  
  R <- str_extract(skills, pattern = "R")
  R[is.na(R)] <- ""
  
  SQL <- str_extract(skills, pattern = "SQL")
  SQL[is.na(SQL)] <- ""
  
  MS_office <- str_extract(skills, pattern = "MS-Office")
  MS_office[is.na(MS_office)] <- ""
  
  skills_vektorisiert <- data.frame(R, python, SQL, MS_office) %>%
    unite(col = Skills, R, python, SQL, MS_office, sep = " ")
  
  
  ## Verpackung in einen Dataframe und anschließend in einen Spreadsheet speichern 
  
  df <- data.frame(
    Jobtitel = job_titles,
    Standort = all_locations,
    Skills = skills_vektorisiert$Skills,
    Unternehmen = company_names,
    Aufgaben = task,
    Link = all_links
  ) %>% 
    separate_rows(Standort, sep = ",\\s") %>% 
    filter(str_detect(Jobtitel, "Praktik|tern"))
  
  # Spreadsheet
  
  dateipfad <- "jobsuche.xlsx"
  if (file.exists(dateipfad)) {
    daten <- import(dateipfad)
    daten <- distinct(rbind(daten,df))
    write.xlsx(daten, file = "jobsuche.xlsx")
  } else {
    write.xlsx(df, file = "jobsuche.xlsx")
  }
}

scraper(url, 6) # scraper(link, Anzahl der seiten der suchergebnisseite)


## Import der Daten nach dem Scrape zur Kartenerstellung zur lokalisierung von Ballungsräumen für Praktika
map <- FALSE
if (map) {
df <- import("jobsuche.xlsx")
length(df$Jobtitel)
anzahl <- df %>%
  mutate(Standort = str_replace_all(Standort, " bei München", "")) %>% 
  count(Standort)

anzahl
# Karte erstellen

geodaten_standorte_unternehmen <- geocode(
  anzahl,
  address = Standort,
  method = "osm",
  lat = lat,
  long = lon
)
print(geodaten_standorte_unternehmen, n = 26)

de_map <- map_data("world", region = c("Germany", "Austria", "Switzerland"))

p <- ggplot() +
  geom_polygon(
    data = de_map,
    aes(x = long, y = lat, group = group),
    fill = "white",
    color = "black"
  ) +
  geom_point(
    data = geodaten_standorte_unternehmen,
    aes(
      x = lon,
      y = lat,
      text = paste0(Standort, ": ", n, " Jobs")
    ),
    color = "blue",
    size = 0.7,
    alpha = 0.5
  )+
  theme_void()+
  guides(size="text")

# Interaktiv machen
ggplotly(p, tooltip = "text") 
}

