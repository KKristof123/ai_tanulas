import math
import random


# =====================================================================
# 1. LÉPÉS: KIEGYENSÚLYOZOTT ADATOK GENERÁLÁSA
# =====================================================================

def adat_generalas(darab):
    nyers_adatok = []
    cel_per_kategoria = darab // 3

    # 1. Kategória: Pontosan 1 megoldás (D = 0) -> cél: 0.5
    while len(nyers_adatok) < cel_per_kategoria:
        a = random.choice([x for x in range(-100, 101) if x!=0])
        b = random.randint(-100, 100)
        c = b**2/(4*a)
        if -100 <= c <= 100:
            nyers_adatok.append([a / 100.0, b / 100.0, c / 100.0, 0.5])

    # 2. Kategória: 0 megoldás (D < 0) -> cél: 0.0
    while len(nyers_adatok) < cel_per_kategoria * 2:
        a = random.choice([x for x in range(-100, 101) if x != 0])
        b = random.randint(-100, 100)
        c = random.randint(-100, 100)
        if b**2 - 4*a*c < 0:
            nyers_adatok.append([a / 100.0, b / 100.0, c / 100.0, 0.0])

    # 3. Kategória: 2 megoldás (D > 0) -> cél: 1.0
    while len(nyers_adatok) <= cel_per_kategoria * 3:
        a = random.choice([x for x in range(-100, 101) if x != 0])
        b = random.randint(-100, 100)
        c = random.randint(-100, 100)
        if b**2 - 4*a*c > 0:
            nyers_adatok.append([a / 100.0, b / 100.0, c / 100.0, 1.0])

    random.shuffle(nyers_adatok)
    return nyers_adatok

adatok = adat_generalas(10000)
print("Generált adatok alakja:", len(adatok))
print("Első 3 sor:\n", adatok[:3])

# =====================================================================
# 2. FÁZIS: AZ AI TANÍTÁSA
# =====================================================================

for i in range(10000):

    a, b, c = random.randint(-100, 100), random.randint(-100, 100), random.randint(-100, 100)
    if b**2 - 4*a*c > 0: mo_db = 1
    elif b**2 - 4*a*c == 0: mo_db = 0.5
    else: mo_db = 0

    # --- FORWARD PASS (előre terjesztés) ---
    z = a * w1 / 100.0 + b * w2 / 100.0 + c * w3 / 100.0 + bias

    y2 = 1 / (1 + e(-z))      # ai tippje / sigmoid függvény
    
    L = 1/2*(y2 - mo_db)**2       # költség függvény / kiszámoljuk a veszteséget (loss)

    if i%1000==0: print(f"Kör {i:6d} | Bemenet: [{a}, {b}, {c}] | AI Tippje: {y2:.6f} | Helyes: {mo_db:.6f} | Hiba: {L:.8f}")


    # --- BACKWARD PASS (visszaterjesztés) - deriválás a láncszabállyal ---
    L_y2 = 1*(y2 - mo_db)     # a veszteség deriváltja az y2 szerint
    y2_z = y2 * (1 - y2)      # a sigmoid függvény deriváltja a z szerint

    z_w1 = a / 100.0                # a z deriváltja a w1 szerint
    z_w2 = b / 100.0                 # a z deriváltja a w2 szerint
    z_w3 = c / 100.0                 # a z deriváltja a w3 szerint
    z_bias = 1                   # a z deriváltja a bias szerint

    # A lánc szabálya szerint a veszteség deriváltja a w1, w2 és bias szerint (gradiens):
    L_w1 = L_y2 * y2_z * z_w1
    L_w2 = L_y2 * y2_z * z_w2
    L_w3 = L_y2 * y2_z * z_w3
    L_bias = L_y2 * y2_z * z_bias

    # --- OPTIMIZATION (súlyok frissítése a tanulási ráta segítségével) ---
    w1 = w1 - t * L_w1
    w2 = w2 - t * L_w2
    w3 = w3 - t * L_w3
    bias = bias - t * L_bias

print("\n--- TANULÁS UTÁNI VÉGEREDMÉNY ---")
print(f"Végső súly (w1): {w1:.4f} | Végső súly (w2): {w2:.4f} | Végső súly (w3): {w3:.4f} | Végső torzítás (bias): {bias:.4f}")

# =====================================================================
# 3. FÁZIS: AZ AI HASZNÁLATA (Inference)
# =====================================================================

print("\nÜdvözöllek az AI kiértékelő zónájában!")
print("Add meg egy másodfokú egyenlet együtthatóit (a, b, c):")
print("(A kilépéshez írd be, hogy: exit)\n")

while True:
    user_input = input("Írj be három számot (-100 és 100 között), vesszővel elválasztva (a,b,c): ")

    if user_input.lower() == "exit":
        print("AI leállítva.")
        break
    try:
        input_a, input_b, input_c = map(float, user_input.split(","))
        if input_a < -100 or input_a > 100 or input_b < -100 or input_b > 100 or input_c < -100 or input_c > 100:
            print(f"Kérlek, csak -100 és 100 közötti értékeket adj meg!\n")
            continue

        if input_b**2 - 4*input_a*input_c > 0: elvart_db = 1
        elif input_b**2 - 4*input_a*input_c == 0: elvart_db = 0.5
        else: elvart_db = 0

        z = input_a * w1 / 100.0 + input_b * w2 / 100.0 + input_c * w3 / 100.0 + bias
        tipp = 1 / (1 + e(-z))  # AI tipp 

        hiba = abs(tipp - elvart_db)
        esely = (1 - hiba) * 100

        print(f"-> AI belső összege (z): {z:.4f} | AI tippje: {tipp:.4f} | Helyes: {elvart_db:.4f}")
        print(f"-> AI végső tippje (valószínűség): {2*tipp:.4f} ({esely:.2f}%)\n")

    except ValueError:
        print(f"Érvénytelen bemenet! Kérlek, csak -100 és 100 közötti értékeket adj meg (a,b,c) formátumban!\n")
