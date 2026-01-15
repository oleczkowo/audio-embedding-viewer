import random
import time
import math
# Importujemy Twoją bibliotekę C++
import algorithms_cpp

# --- KONFIGURACJA ---
DIM = 512          # Musi być 512, bo tak ustawiliśmy w C++
NUM_POINTS = 1000  # Ile punktów wrzucamy do bazy
K = 5              # Ilu sąsiadów szukamy

def generate_vector():
    """Generuje losowy wektor 512-wymiarowy"""
    return [random.random() for _ in range(DIM)]

def dist_sq(a, b):
    """Zwykła funkcja dystansu w Pythonie (do weryfikacji)"""
    return sum((x - y) ** 2 for x, y in zip(a, b))

print(f"--> Generowanie {NUM_POINTS} losowych wektorów...")
data = []
ids = []
for i in range(NUM_POINTS):
    data.append(generate_vector())
    ids.append(i) # ID to po prostu indeks

# --- TEST BALLTREE ---
print("--> Budowanie C++ BallTree...")
tree = algorithms_cpp.BallTree()
start = time.time()
tree.fit(data, ids)
end = time.time()
print(f"    Zbudowano w {end - start:.4f} sekundy.")

# Generujemy zapytanie (nowy, losowy wektor)
query = generate_vector()

print(f"--> Szukanie {K} najbliższych sąsiadów (BallTree)...")
start = time.time()
cpp_results = tree.get_knn(query, K)
end = time.time()
print(f"    Znaleziono w {end - start:.6f} sekundy.")
print(f"    Wyniki C++ (ID, Dystans): {cpp_results}")

# --- WERYFIKACJA (BRUTE FORCE PYTHON) ---
print("\n--> Weryfikacja poprawności (Python Brute Force)...")
# Liczymy odległość do WSZYSTKICH punktów ręcznie
bf_results = []
for i in range(NUM_POINTS):
    d = math.sqrt(dist_sq(query, data[i]))
    bf_results.append((i, d))

# Sortujemy i bierzemy K najlepszych
bf_results.sort(key=lambda x: x[1])
best_python = bf_results[:K]
print(f"    Wyniki Py  (ID, Dystans): {best_python}")

# --- PORÓWNANIE ---
print("\n--> WERDYKT:")
matches = 0
for i in range(K):
    # Porównujemy ID (indeks 0 w krotce)
    if cpp_results[i][0] == best_python[i][0]:
        matches += 1

if matches == K:
    print("✅ SUKCES! Wyniki C++ są identyczne z Pythonem.")
else:
    print("❌ BŁĄD! Wyniki się różnią.")

# --- TEST DUPLIKATÓW (SEARCH) ---
print("\n--> Test metody search (duplikaty)...")
# Sprawdzamy wektor, który NA PEWNO jest w bazie (pierwszy z listy)
existing_vec = data[0]
found = tree.search(existing_vec)
if found:
    print("✅ Poprawnie wykryto istniejący wektor.")
else:
    print("❌ Błąd: Nie wykryto wektora, który jest w bazie!")

# Sprawdzamy wektor losowy (szansa że jest identyczny to 0)
not_found = tree.search(generate_vector())
if not not_found:
    print("✅ Poprawnie zignorowano nowy wektor.")
else:
    print("❌ Błąd: Wykryto duplikat dla losowego wektora!")
