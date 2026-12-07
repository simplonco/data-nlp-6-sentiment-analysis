---
title: "NLP 6: Sentiment analysis"
description: "Réunis toutes les notions de NLP : nettoie des tweets, vectorise-les et entraîne des modèles de classification de sentiments."
show_toc: true
---

## Objectif

Il est temps de réunir toutes les notions précédentes!

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "NLP 5 : TfIdf"](https://simplonco.github.io/data-nlp-5-tfidf/)

## Challenge

1. Importe [ce dataset](https://github.com/murpi/wilddata/raw/master/quests/tweets.zip) de tweets dans un DataFrame.
2. Conserve uniquement les tweets positifs et négatifs (donc tu exclus les `neutrals`). Quel est le pourcentage de tweets positifs/négatifs ?
3. Crée une fonction que tu appelleras `clean` qui prend pour paramètre une phrase (donc un texte `str`) et qui retourne un texte (`str`) de tokens après application d'un **stemmer** ou d'un **lemmatizer**, séparés par des espaces.  
   Tu peux tester ta fonction avec cette phrase, elle doit retourner quelque chose ressemblant à ce résultat :

   ```python
   print(clean("You are better when I am well."))
   # you be well when I be well .
   ```

4. Récupère la liste des stopwords anglais depuis NLTK, et copie-la dans une liste `stopwordsenglish`. Complète ta fonction `clean` pour qu'elle supprime la ponctuation et les stopwords.
5. Applique cette fonction `clean` à la colonne `text` de ton DataFrame. Stocke le résultat dans une nouvelle colonne `clean` du DataFrame. (Le traitement peut durer 2 ou 3 minutes)  
   Tu dois maintenant avoir un DataFrame qui ressemble à celui-ci (moins les pronoms, la ponctuation et peut-être d'autres mots en fonction des stopwords que tu as nettoyé) :

   ![](images/dataframe-tweets-lemmatises.png)

6. Copie la colonne `clean` dans une **Serie** `X`, et la colonne `sentiment` dans une **Serie** `y`. Applique un train-test split avec la taille du jeu d'entrainement à `0.75` avec le `random_state = 32`.
7. Applique un `CountVectorizer` et entraine des modèles de classification.
8. Applique un `TfidfVectorizer` et entraine des modèles de classification.
9. Compare les scores, quels paramètres permettent d'avoir les meilleurs scores ?

Bonus : maintenant c'est à toi d'améliorer ton modèle :

- En cherchant des paramètres de modèles : par gridsearch et crossvalidation par exemple ;
- En changeant la préparation du texte : par exemple certaines ponctuations peuvent aider le modèle, le point d'exclamation notamment.

### Critères de réussite

- Le texte a subi le preprocessing demandé (stop words, stemmer/lemmatizer).
- *CountVectorizer* et *TfidfVectorizer* sont utilisées pour le preprocessing, et leur performances sont comparées.
- Les classifications de tweets sont effectués
- Les performances des modèles sont mesurées.
- Toutes les étapes sont réalisées.

---

[Voir la solution](solution){:.alert-info}
