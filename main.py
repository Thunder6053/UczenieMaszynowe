from sklearn.feature_extraction.text import CountVectorizer
# Przykładowe dokumenty tekstowe
documents = [
"To jest pierwszy dokument.",
"Dokument numer dwa.",
"Ostatni dokument w tym zbiorze."
]
# Inicjalizacja obiektu CountVectorizer
vectorizer = CountVectorizer()
# Przetwarzanie i transformacja dokumentów za pomocą Bag of Words
X = vectorizer.fit_transform(documents)
# Wyświetlenie słownika (unikalnych słów)
print("Słownik (unikalne słowa):", vectorizer.get_feature_names_out())
# Wyświetlenie macierzy Bag of Words
print("Macierz Bag of Words:")
print(X.toarray())