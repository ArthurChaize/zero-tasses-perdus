# zero-tasses-perdus
Pour ne perdre aucune tasse de chocolat chaud 

## Application de prévision

Cette application prédit les ventes du 17 au 24 décembre 2026 à partir des données
historique de 2024 à 2026. Elle affiche :

- la courbe des ventes observées et prévisionnelles ;
- les jours forts surlignés en jaune ;
- la moyenne des ventes pour chaque jour de la semaine ;
- les prévisions avec température, pluie et animation ;
- un plan de stock journalier du 17 au 24 décembre ;
- une marge de sécurité réglable de 0 % à 30 % ;
- un export CSV des prévisions.
- des embeddings locaux pour rechercher les journées historiques similaires ;
- une base vectorielle ChromaDB persistante ;
- un conteneur Docker prêt à l'emploi.

### Lancer l'application

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

### Mode Docker

```bash
docker compose up --build
```

L'application sera disponible sur http://localhost:8501.

## Objectif pédagogique

Ce projet est conçu pour apprendre l'intelligence artificielle prévisionnelle.
Il utilise une base de données vectorielle ChromaDB et de l'embedding pour
rechercher les journées historiques les plus similaires au contexte météo,
aux animations et au jour de la semaine, puis enrichir les prévisions de ventes.
