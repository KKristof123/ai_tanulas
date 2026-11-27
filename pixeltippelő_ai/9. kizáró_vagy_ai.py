import math
import random

# =====================================================================
# 1. FÁZIS: ADATOK ELŐKÉSZÍTÉSE
# =====================================================================

adatok = [(0.0, 0.0, 0.0),
          (1.0, 0.0, 1.0),
          (0.0, 1.0, 1.0),
          (1.0, 1.0, 0.0)] # tanító adatok (bemenet1, bemenet2, cél)


w11, w12, b1 = random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1) # 1. rejtett neuron
w21, w22, b2 = random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1) # 2. rejtett neuron
w1, w2, b   = random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1) # Kimeneti neuron
t = 5 # tanulási ráta (learning rate)
e = math.exp

# =====================================================================
# 2. FÁZIS: AZ AI TANÍTÁSA
# =====================================================================

for i in range(1000000):

    x1, x2, y = random.choice(adatok)

   # 1. réteg (2 külön egyenes partvonal)
    z1 = w11 * x1 + w12 * x2 + b1
    h1 = 1 / (1 + e(-z1))

    z2 = w21 * x1 + w22 * x2 + b2
    h2 = 1 / (1 + e(-z2))

    # 2. réteg (A két válasz összegzése)
    z = w1 * h1 + w2 * h2 + b
    y2 = 1 / (1 + e(-z))     # ai tippje / sigmoid függvény
    
    L = 1/2*(y2 - y)**2       # költség függvény / kiszámoljuk a veszteséget (loss)

    #kiiratás
    if i%1000==0: print(f"Kör {i:6d} | Bemenet: [{x1}, {x2}] | AI Tippje: {y2:.6f} | Hiba: {L:.8f}")


    # --- BACKWARD PASS (visszaterjesztés) - deriválás a láncszabállyal ---
    L_y2 = 1*(y2 - y)         # a veszteség deriváltja az y2 szerint
    y2_z = y2 * (1 - y2)      # a sigmoid függvény deriváltja a z szerint

    z_w1 = h1;      z_w2 = h2;      z_b = 1

    z_h1 = w1;      h1_z1 = h1 * (1 - h1);      z1_w11 = x1;    z1_w12 = x2;    z1_b1 = 1
    z_h2 = w2;      h2_z2 = h2 * (1 - h2);      z2_w21 = x1;    z2_w22 = x2;    z2_b2 = 1


    # A lánc szabálya szerint a veszteség deriváltja a w1, w2 és b szerint (gradiens):
    L_w1 = L_y2 * y2_z * z_w1;      L_w2 = L_y2 * y2_z * z_w2;      L_b = L_y2 * y2_z * z_b

    L_w11 = L_y2 * y2_z * z_h1 * h1_z1 * z1_w11;      L_w12 = L_y2 * y2_z * z_h1 * h1_z1 * z1_w12;      L_b1 = L_y2 * y2_z * z_h1 * h1_z1 * z1_b1
    L_w21 = L_y2 * y2_z * z_h2 * h2_z2 * z2_w21;      L_w22 = L_y2 * y2_z * z_h2 * h2_z2 * z2_w22;      L_b2 = L_y2 * y2_z * z_h2 * h2_z2 * z2_b2

    # --- OPTIMIZATION (súlyok frissítése a tanulási ráta segítségével) ---
    w11 -= t * L_w11;   w12 -= t * L_w12;   b1 -= t * L_b1
    w21 -= t * L_w21;   w22 -= t * L_w22;   b2 -= t * L_b2

    w1 -= t * L_w1;     w2 -= t * L_w2;     b -= t * L_b


print("\n--- TANULÁS UTÁNI VÉGEREDMÉNY ---")
print(f"Végső súly (w1): {w1:.4f} | Végső súly (w2): {w2:.4f} | Végső torzítás (b): {b:.4f}")

# =====================================================================
# 3. FÁZIS: AZ AI HASZNÁLATA (Inference)
# =====================================================================

print("\nÜdvözöllek az AI kiértékelő zónájában!")
print("Adj meg két bemenetet vesszővel elválasztva.")
print("(A kilépéshez írd be, hogy: exit)\n")

while True:
    user_input = input("Írj be két számot (0 és/vagy 1), vesszővel elválasztva (x,y): ")

    if user_input.lower() == "exit":
        print("AI leállítva.")
        break
    try:
        input_x1, input_x2 = map(float, user_input.split(","))
        if input_x1 < 0 or input_x1 > 1 or input_x2 < 0 or input_x2 > 1:
            print(f"Kérlek, csak 0 és/vagy 1 értékeket adj meg!\n")
            continue


        z1 = w11 * input_x1 + w12 * input_x2 + b1
        h1 = 1 / (1 + e(-z1))

        z2 = w21 * input_x1 + w22 * input_x2 + b2
        h2 = 1 / (1 + e(-z2))

        z = w1 * h1 + w2 * h2 + b
        tipp = 1 / (1 + e(-z))


        print(f"-> AI belső összege (z): {z:.4f} | AI tippje: {tipp:.4f}")
        
        if tipp < 0.5:
            vegso_tipp = 0
            esely = (1 - tipp) * 100
        else:
            vegso_tipp = 1
            esely = tipp * 100

        print(f"-> AI végső tippje (valószínűség): {vegso_tipp:.4f} ({esely:.2f}%)\n")

    except ValueError:
        print(f"Érvénytelen bemenet! Kérlek, csak csak 0 és/vagy 1 értékeket adj meg (x,y) formátumban!\n")