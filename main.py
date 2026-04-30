# Importowanie niezbędnych bibliotek
import pandas as pd  # Biblioteka do pracy z tabelami danych (DataFrame)
import numpy as np  # Biblioteka do obliczeń numerycznych, generowania danych
import matplotlib.pyplot as plt  # Biblioteka do tworzenia wykresów
from sklearn.preprocessing import StandardScaler  # Klasa do standaryzacji danych

# Ustawienie ziarna dla losowości, aby wyniki były powtarzalne
np.random.seed(42)

# Generowanie danych losowych z rozkładu normalnego
data = {
    'A': np.random.normal(5, .5, 100),  # Dane dla kolumny A, średnia = 5, odchylenie = 0.5, 100 wartości
    'B': np.random.normal(0, 200, 100),  # Dane dla kolumny B, średnia = 0, odchylenie = 200, 100 wartości
}

# Dodanie wartości odstających (outliers) do danych
outliers = [40.5, 50.0, None, -4.0]  # Wartości odstające, w tym brakująca wartość None
data['A'] = np.concatenate([data['A'], outliers])  # Dodanie wartości odstających do kolumny A
data['B'] = np.concatenate([data['B'], outliers])  # Dodanie wartości odstających do kolumny B

# Tworzenie ramki danych z wygenerowanych danych
df = pd.DataFrame(data)  # Konwersja słownika do DataFrame

# Usunięcie brakujących wartości z ramki danych
df = df.dropna()  # Usunięcie wszystkich wierszy, które zawierają brakujące wartości (NaN)

# Tworzenie histogramu dla pierwotnych danych (A i B)
# plt.hist(df['A'], bins=20, alpha=0.7, label='A')  # Histogram kolumny A z 20 przedziałami
# plt.hist(df['B'], bins=20, alpha=0.7, label='B')  # Histogram kolumny B z 20 przedziałami
# plt.legend()  # Dodanie legendy
# plt.title('Histogram danych')  # Tytuł wykresu
# plt.xlabel('Wartości')  # Etykieta osi x
# plt.ylabel('Częstotliwość')  # Etykieta osi y
# plt.show()  # Wyświetlenie wykresu

# Obliczanie średniej i odchylenia standardowego dla kolumny A
mean = df['A'].mean()  # Obliczanie średniej wartości dla kolumny A
std = df['A'].std()  # Obliczanie odchylenia standardowego dla kolumny A
print("Średnia: ", mean)  # Wyświetlenie średniej
print("Odchylenie:", std)  # Wyświetlenie odchylenia standardowego

# Usuwanie wartości odstających z kolumny A, używając reguły 1 odchylenia standardowego od średniej
df = df[(df['A'] >= (mean - 1*std)) & (df['A'] <= (mean + 1*std))]  # Zachowanie tylko wartości w zakresie średnia ± 1*std

# Wyświetlenie histogramu oczyszczonych danych dla kolumny A
plt.hist(df['A'], bins=20, alpha=0.7, label='A - Oczyszczone')  # Histogram kolumny A po usunięciu wartości odstających
plt.legend()  # Dodanie legendy
plt.title('Histogram oczyszczonych danych dla A')  # Tytuł wykresu
plt.xlabel('Wartości')  # Etykieta osi x
plt.ylabel('Częstotliwość')  # Etykieta osi y
plt.show()  # Wyświetlenie wykresu

# Rysowanie wykresu punktowego przed standaryzacją danych
plt.figure(figsize=(12, 6))  # Ustawienie rozmiaru wykresu
plt.subplot(1, 2, 1)  # Tworzenie podwykresu (1 rząd, 2 kolumny, pierwszy wykres)
plt.scatter(df['A'], df['B'], color='blue', alpha=0.7)  # Wykres punktowy dla kolumn A i B (niestandaryzowane)
plt.title('Przed standaryzacją')  # Tytuł podwykresu
plt.xlabel('A')  # Etykieta osi x
plt.ylabel('B')  # Etykieta osi y

# Standaryzacja danych - przekształcenie kolumn A i B do skali z średnią 0 i odchyleniem 1
scaler = StandardScaler()  # Inicjalizacja obiektu standaryzatora
df[['A', 'B']] = scaler.fit_transform(df[['A', 'B']])  # Przekształcenie danych w kolumnach A i B

# Rysowanie wykresu punktowego po standaryzacji danych
plt.subplot(1, 2, 2)  # Drugi podwykres (1 rząd, 2 kolumny, drugi wykres)
plt.scatter(df['A'], df['B'], color='green', alpha=0.7)  # Wykres punktowy dla kolumn A i B (standaryzowane)
plt.title('Po standaryzacji')  # Tytuł podwykresu
plt.xlabel('A (Standaryzowane)')  # Etykieta osi x
plt.ylabel('B (Standaryzowane)')  # Etykieta osi y

# Wyświetlenie obu podwykresów obok siebie
plt.tight_layout()  # Dopasowanie układu wykresów
plt.show()  # Wyświetlenie wszystkich wykresów
