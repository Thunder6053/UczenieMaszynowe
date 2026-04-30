import pandas as pd
from sklearn.utils import shuffle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

with open('../positive.txt', 'r', encoding='utf-8') as file:pozytywne_recenzje = file.readlines()
with open('../negative.txt', 'r', encoding='utf-8') as file:negatywne_recenzje = file.readlines()

positive_df = pd.DataFrame({'text': pozytywne_recenzje, 'class': 0})
negative_df = pd.DataFrame({'text': negatywne_recenzje, 'class': 1})

df = pd.concat([positive_df, negative_df], ignore_index=True)
df = shuffle(df, random_state=42)

# 2. Podziel dane na zbiór treningowy i testowy
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['class'], test_size=0.2, random_state=42
)

# 3. Utwórz listę klasyfikatorów
classifiers = [
    ('Decision Tree', DecisionTreeClassifier()),
    ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('SVM', SVC())
]

# 6. Utwórz listę różnych kombinacji CountVectorizer
vectorizers = [
    ('Default', CountVectorizer()),
    ('Without short words', CountVectorizer(token_pattern=r'\b\w{3,}\b')),
    ('Bigram', CountVectorizer(ngram_range=(2, 2))),
    ('Trigram', CountVectorizer(ngram_range=(3, 3)))
]

# 4. Utwórz pętlę, która przetestuje wszystkie klasyfikatory z różnymi vectorizerami
results = []

for vectorizer_name, vectorizer in vectorizers:
    for classifier_name, classifier in classifiers:
        # Utwórz pipeline z vectorizerem i klasyfikatorem
        pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('classifier', classifier)
        ])

        # Ocena krzyżowa (cross-validation)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='accuracy')

        # Trenuj model
        pipeline.fit(X_train, y_train)

        # Przewiduj na zbiorze testowym
        y_pred = pipeline.predict(X_test)

        # Oceniaj wyniki
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)

        # Dodaj wyniki do listy
        results.append({
            'Vectorizer': vectorizer_name,
            'Classifier': classifier_name,
            'Mean Accuracy': cv_scores.mean(),
            'Cross-Validation Scores': cv_scores,
            'Test Accuracy': accuracy,
            'Classification Report': report
        })

# 5. Wyświetl wyniki
for result in results:
    print(f"Vectorizer: {result['Vectorizer']}")
    print(f"Classifier: {result['Classifier']}")
    print(f"Cross-Validation Scores: {result['Cross-Validation Scores']}")
    print(f"Mean CV Accuracy: {result['Mean Accuracy']:.4f}")
    print(f"Test Accuracy: {result['Test Accuracy']:.4f}")
    print("Classification Report:")
    print(result['Classification Report'])
    print("=" * 50)
