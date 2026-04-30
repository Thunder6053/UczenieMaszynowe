import pandas as pd
from sklearn.utils import shuffle
from collections import Counter

# 1. Wczytaj dane z plików
with open('../positive.txt', 'r', encoding='utf-8') as file:pozytywne_recenzje = file.readlines()
with open('../negative.txt', 'r', encoding='utf-8') as file:negatywne_recenzje = file.readlines()

# 2. Przydziel klasy (0 - positive, 1 - negative)
pos = pd.DataFrame({'text': pozytywne_recenzje, 'class': 0})
neg = pd.DataFrame({'text': negatywne_recenzje, 'class': 1})

# 3. Połącz ramki danych
df = pd.concat([pos, neg], ignore_index=True)

# 4. Zmieszaj (shuffle) zestaw danych
df = shuffle(df, random_state=68)

# 5. Przedstaw dane za pomocą df.head
print("Pierwsze 5 rekordów:")
print(df.head())

# 6. Utwórz słownik „Bag of Words”
# Tokenizacja i tworzenie listy słów
wszystkie_slowa = " ".join(df['text']).split()

# Tworzenie słownika Bag of Words
bag_of_words = Counter(wszystkie_slowa)

# 7. Pokaż, które słowa występują najczęściej dla całego zbioru
najczestsze_slowa = bag_of_words.most_common(10)
print("\n10 najczęstszych słów w całym zbiorze:")
for slowo, liczba in najczestsze_slowa:
    print(f"{slowo}: {liczba}")

# 8. Pokaż, które słowa występują najczęściej dla zbioru negative a które dla positive
pozytywne_slowa = Counter(" ".join(df[df['class'] == 0]['text']).split())
negatywne_slowa = Counter(" ".join(df[df['class'] == 1]['text']).split())

najczestsze_pozytywne = pozytywne_slowa.most_common(10)
najczestsze_negatywne = negatywne_slowa.most_common(10)

print("\n10 najczęstszych słów w zbiorze pozytywnym:")
for slowo, liczba in najczestsze_pozytywne:
    print(f"{slowo}: {liczba}")

print("\n10 najczęstszych słów w zbiorze negatywnym:")
for slowo, liczba in najczestsze_negatywne:
    print(f"{slowo}: {liczba}")
