import re
# Przykładowe dokumenty tekstowe
documents = [
    "To jest pierwszy dokument.",
    "Dokument numer dwa.",
    "Ostatni dokument w tym zbiorze."
]

# Tokenizacja i oczyszczanie tekstu (użyj metody split)
def preprocess_text(text):
    # Usunięcie znaków interpunkcyjnych i zamiana na małe litery
    text = re.sub(r'[^\w\s]', '', text.lower())
    # Tokenizacja po spacjach
    tokens = text.split()
    return tokens

# Stworzenie słownika i policzenie częstości słów
word_counts = {}
for document in documents:
    tokens = preprocess_text(document)
    for token in tokens:
        if token in word_counts:
            word_counts[token] += 1
        else:
            word_counts[token] = 1

# utwórz listę z kluczy słownika (użyj list() oraz slownik.keys())
vocabulary = list(word_counts.keys())

# Utworzenie macierzy Bag of Words
bow_matrix = []
for document in documents:
    tokens = preprocess_text(document)
    # dla danego dokumentu utwórz wektor BoW na podstawie vocabulary
    bow_vector = [tokens.count(word) for word in vocabulary]
    # dodaj wektor do macierzy BoW
    bow_matrix.append(bow_vector)

# Wyświetlenie słownika (unikalne słowa)
print("Słownik (unikalne słowa):", vocabulary)

# Wyświetlenie macierzy Bag of Words
print("Macierz Bag of Words:")
for bow_vector in bow_matrix:
    print(bow_vector)
