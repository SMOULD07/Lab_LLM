# Lab – Large Language Models

TP du module **Multi-modalité et IA générative (IFLCE055)** – Master 2 Informatique, parcours VMI (Université Paris Cité).

Ce TP compare plusieurs stratégies pour adapter un modèle de langage pré-entraîné à une tâche de texte, avec Hugging Face :

1. inférence sans entraînement
2. linear probing
3. fine-tuning (complet et partiel)
4. bonus : LoRA, puis la même démarche sur de la génération de texte

## Contenu du dépôt

| Fichier | Description |
|---|---|
| `lab-llm.ipynb` | Notebook complet (code, sorties, commentaires) |
| `Rapport_TP_LLM.pdf` | Rapport rendu (code, résultats, interprétation) |

## Données et modèles

- **Jeu de données :** [rotten_tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes), 10 662 critiques de films (8 530 train, 1 066 validation, 1 066 test), classes équilibrées (négatif / positif).
- **Classification :** [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) (RoBERTa, 3 classes à l'origine, ramené à 2 classes).
- **Génération :** `distilgpt2`.

## Partie 1 – Inférence sans entraînement

- Chargement du modèle avec `transformers.pipeline` (`top_k=None` pour récupérer les scores de toutes les étiquettes).
- Prédiction binaire en comparant les scores `positive` et `negative` (la classe `neutral` est ignorée).
- Affichage des tokens, de leurs IDs et de leurs embeddings (dimension 768) sur « I love this movie! ».

## Parties 2 et 3 – Classification avec RoBERTa

| Méthode | Paramètres entraînés | Accuracy (test) | F1 macro (test) |
|---|---|---|---|
| Inférence sans entraînement | 0 | 80,02 % | 79,89 % |
| Linear probing (tête seule, 10 epochs) | ≈ 0,59 M (0,5 %) | 83,02 % | 83,02 % |
| Fine-tuning partiel (6 dernières couches + tête) | 43,1 M (34,6 %) | 85,83 % | 85,83 % |
| Fine-tuning complet | 124,6 M (100 %) | 87,05 % | 87,05 % |

Plus on adapte de paramètres, meilleur est le score. Le fine-tuning partiel reste proche du complet pour environ un tiers des paramètres. Les écarts entre méthodes proches (complet et partiel) restent de l'ordre de la marge d'erreur (une seule exécution, seed 42).

## Bonus 1 – LoRA (classification)

Matrices de rang 8 sur les projections `query` et `value` : 887 042 paramètres entraînables, soit 0,71 % du modèle. Résultat de **88 %** d'accuracy et de F1 sur la **validation** (pas encore évalué sur le test, donc à comparer avec prudence au tableau ci-dessus).

## Bonus 2 – Génération de texte (distilgpt2)

Les stratégies sont comparées par la perplexité sur le test (plus bas = mieux).

| Méthode | Paramètres entraînés | Perplexité |
|---|---|---|
| Zero-shot | 0 | 180,78 |
| Linear probing (`lm_head` détachée des embeddings) | 38,6 M (32,0 %) | 86,96 |
| LoRA (`c_attn`, rang 8) | 0,15 M (0,18 %) | 75,28 |
| Fine-tuning partiel (3 derniers blocs) | 21,3 M (26,0 %) | 71,88 |
| Fine-tuning complet | 100 % | 58,72 |

Sans entraînement, le modèle génère du texte de style journalistique. Après adaptation, il produit des textes qui ressemblent à des critiques de films.

## Limites

- Une seule exécution par méthode (seed 42).
- Learning rates différents en génération (5e-4 pour linear probing et LoRA, 5e-5 pour les autres).
- La perplexité ne mesure pas directement la qualité des textes générés.

## Lancer le notebook

```bash
pip install transformers datasets accelerate scikit-learn pandas numpy matplotlib seaborn peft
jupyter notebook lab-llm.ipynb
```

Un GPU est recommandé (le notebook a été exécuté sur Google Colab).

## Auteur

OULD HOCINE Samir
