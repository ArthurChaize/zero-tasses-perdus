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

### Lancer l'application

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```
