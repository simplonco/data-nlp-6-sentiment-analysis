---
title: "NLP 6: Sentiment analysis - Solution"
description: "Réunis toutes les notions de NLP : nettoie des tweets, vectorise-les et entraîne des modèles de classification de sentiments."
show_toc: true
parent: "NLP 6: Sentiment analysis"
---

Voici une solution au challenge. Ce n'est pas la seule possible, mais elle fonctionne ! Tes scores peuvent être légèrement différents selon le stemmer ou le lemmatizer que tu as choisi.

## 1. Importer les tweets

```python
import pandas as pd

df = pd.read_csv("https://github.com/murpi/wilddata/raw/master/quests/tweets.zip")
print(df.shape)
# (27480, 4)
```

## 2. Garder les tweets positifs et négatifs

```python
df = df[df['sentiment'] != 'neutral']
print(df['sentiment'].value_counts(normalize=True))
```

Sortie :

```text
sentiment
positive    0.524476
negative    0.475524
Name: proportion, dtype: float64
```

Il y a 52,4 % de tweets positifs et 47,6 % de tweets négatifs.

## 3. La fonction clean

Cette solution utilise le lemmatizer de spaCy : chaque token est remplacé par son lemma, puis les lemmas sont rassemblés en une seule chaîne de caractères avec `join`.

```python
import spacy

nlp = spacy.load('en_core_web_sm')

def clean(sentence):
  lemmas = [token.lemma_ for token in nlp(sentence)]
  return " ".join(lemmas)

print(clean("You are better when I am well."))
# you be well when I be well .
```

## 4. Supprimer la ponctuation et les stopwords

Chaque token de spaCy possède un attribut `is_punct`, qui vaut `True` si le token est un signe de ponctuation. Le lemma est passé en minuscules avant d'être comparé à la liste des stopwords, qui ne contient que des minuscules.

```python
import nltk
nltk.download('popular')

stopwordsenglish = nltk.corpus.stopwords.words("english")

def clean(sentence):
  lemmas = []
  for token in nlp(sentence):
    lemma = token.lemma_.lower()
    if not token.is_punct and lemma not in stopwordsenglish:
      lemmas.append(lemma)
  return " ".join(lemmas)

print(clean("You are better when I am well."))
# well well
```

Il ne reste que `well well` : `you`, `be`, `when` et `i` sont tous des stopwords.

## 5. Appliquer clean à tous les tweets

```python
df['clean'] = df['text'].apply(clean)

pd.set_option('display.max_colwidth', 45)
print(df[['text', 'clean']].head(3))
```

Sortie :

```text
                                           text                      clean
1   Sooo SAD I will miss you here in San Die...    sooo sad miss san diego
2                     my boss is bullying me...                 boss bully
3                what interview! leave me alone      interview leave alone
```

## 6. Train test split

```python
from sklearn.model_selection import train_test_split

X = df['clean']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.75, random_state=32)
print(X_train.shape, X_test.shape)
# (12272,) (4091,)
```

## 7. CountVectorizer et modèles de classification

Pour comparer plusieurs vectorizers et plusieurs modèles sans recopier le code, les étapes sont regroupées dans une fonction. Elle respecte l'ordre vu dans la ressource NLP 4 : `fit` du vectorizer sur le jeu d'entraînement seulement, puis `transform` des deux jeux.

Deux modèles de classification sont entraînés : une régression logistique et un arbre de décision.

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

def evaluate(vectorizer):
  vectorizer.fit(X_train)
  X_train_vect = vectorizer.transform(X_train)
  X_test_vect = vectorizer.transform(X_test)
  print(X_train_vect.shape[1], "colonnes")

  for model in [LogisticRegression(), DecisionTreeClassifier(random_state=32)]:
    model.fit(X_train_vect, y_train)
    train_score = round(model.score(X_train_vect, y_train), 3)
    test_score = round(model.score(X_test_vect, y_test), 3)
    print(type(model).__name__, train_score, test_score)

evaluate(CountVectorizer())
# 13735 colonnes
# LogisticRegression 0.956 0.865
# DecisionTreeClassifier 1.0 0.815
```

## 8. TfidfVectorizer et modèles de classification

```python
evaluate(TfidfVectorizer())
# 13735 colonnes
# LogisticRegression 0.928 0.866
# DecisionTreeClassifier 1.0 0.815
```

## 9. Comparaison des scores

On peut aussi essayer d'autres paramètres, par exemple en ajoutant les bigrammes :

```python
evaluate(CountVectorizer(ngram_range=(1, 2)))
# 76613 colonnes
# LogisticRegression 0.992 0.871
# DecisionTreeClassifier 1.0 0.82
```

```python
evaluate(TfidfVectorizer(ngram_range=(1, 2)))
# 76613 colonnes
# LogisticRegression 0.959 0.865
# DecisionTreeClassifier 1.0 0.816
```

| Vectorizer | Modèle | Score d'entraînement | Score de test |
| --- | --- | --- | --- |
| `CountVectorizer()` | Régression logistique | 0.956 | 0.865 |
| `CountVectorizer()` | Arbre de décision | 1.0 | 0.815 |
| `TfidfVectorizer()` | Régression logistique | 0.928 | 0.866 |
| `TfidfVectorizer()` | Arbre de décision | 1.0 | 0.815 |
| `CountVectorizer(ngram_range=(1, 2))` | Régression logistique | 0.992 | **0.871** |
| `CountVectorizer(ngram_range=(1, 2))` | Arbre de décision | 1.0 | 0.82 |
| `TfidfVectorizer(ngram_range=(1, 2))` | Régression logistique | 0.959 | 0.865 |
| `TfidfVectorizer(ngram_range=(1, 2))` | Arbre de décision | 1.0 | 0.816 |

Ce qu'on peut en retenir :

- la régression logistique est nettement meilleure que l'arbre de décision, qui apprend le jeu d'entraînement par cœur (score de 1.0) et généralise moins bien ;
- `CountVectorizer` et `TfidfVectorizer` donnent des scores de test très proches ;
- le meilleur score de test (0.871) est obtenu avec `CountVectorizer`, les bigrammes et une régression logistique.

Dans les ressources NLP 4 et NLP 5, la régression logistique obtenait 0.877 et 0.873 sur le jeu de test, **sans aucun nettoyage** du texte. Ici, le nettoyage a divisé le nombre de colonnes (13735 au lieu de 15806), mais il a aussi supprimé de l'information utile : `not` fait partie des stopwords, et la ponctuation a disparu. Un preprocessing n'améliore pas automatiquement un modèle : il doit être adapté au contexte.
{:.alert-warning}

## Bonus : pistes d'amélioration

- **Adapter les stopwords** : retirer de `stopwordsenglish` les mots qui portent du sens pour l'analyse de sentiments (`not`, `no`...), puis relancer `clean`.
- **Garder certaines ponctuations**, comme le point d'exclamation, en modifiant la condition de la fonction `clean`.
- **Chercher les meilleurs paramètres** avec un `GridSearchCV` : le paramètre `C` de la régression logistique, `ngram_range` ou `max_features` du vectorizer. En plaçant le vectorizer et le modèle dans un `Pipeline`, la validation croisée refait le `fit` du vectorizer sur chaque découpage, sans fuite de données.
