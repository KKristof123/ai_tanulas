import math
import random

# =====================================================================
# 1. FÁZIS: ADATOK ELŐKÉSZÍTÉSE
# =====================================================================

adatok = [(0.0, 0.0, 0.0),
          (1.0, 0.0, 1.0),
          (0.0, 1.0, 1.0),
          (1.0, 1.0, 0.0)] # tanító adatok (bemenet1, bemenet2, cél)


w1, w2, b   = random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1) # Kimeneti neuron
t = 0.1 # tanulási ráta (learning rate)
e = math.exp

# =====================================================================
# 2. FÁZIS: AZ AI TANÍTÁSA
# =====================================================================

for i in range(1000000):

    x1, x2, y = random.choice(adatok)

    # --- FORWARD PASS ---
    z = w1 * x1 + w2 * x2 + b
    y2 = -(z ** 2) + 1          # AI tippje: lefelé nyíló parabola (domb)
    
    L = 1/2 * (y2 - y) ** 2     # Költségfüggvény (loss)

    if i % 1000 == 0:
        print(f"Kör {i:5d} | Bemenet: [{x1:.0f}, {x2:.0f}] | AI Tippje: {y2:.6f} | Hiba: {L:.8f}")

    # --- BACKWARD PASS (Láncszabály a másodfokú függvényre) ---
    L_y2 = y2 - y               # A veszteség deriváltja az y2 szerint
    y2_z = -2 * z               # A -(z^2) + 1 függvény deriváltja a z szerint!

    z_w1 = x1
    z_w2 = x2
    z_b  = 1

    # Gradiensek
    L_w1 = L_y2 * y2_z * z_w1
    L_w2 = L_y2 * y2_z * z_w2
    L_b  = L_y2 * y2_z * z_b

    # --- OPTIMIZATION ---
    w1 -= t * L_w1
    w2 -= t * L_w2
    b  -= t * L_b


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

        z = w1 * input_x1 + w2 * input_x2 + b
        tipp = -(z ** 2) + 1   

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