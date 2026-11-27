import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# Alapértelmezett értékek (pont a 0.8-as lépcsőd)
kezdo_w = 50.0
kezdo_b = -40.0

x = np.linspace(-0.5, 1.5, 500)

def sigmoid(x, w, b):
    z = np.clip(w * x + b, -500, 500)
    return 1 / (1 + np.exp(-z))

# Ablak és grafikon létrehozása
fig, ax = plt.subplots(figsize=(8, 5))
plt.subplots_adjust(bottom=0.28)

gorbe, = ax.plot(x, sigmoid(x, kezdo_w, kezdo_b), lw=3, color="#2563eb", label="Sigmoid(w*x + b)")
valtopont = ax.axvline(-kezdo_b / kezdo_w, color="red", linestyle="--", alpha=0.7, label="Váltópont (z = 0)")

ax.set_xlim(-0.2, 1.2)
ax.set_ylim(-0.1, 1.1)
ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
ax.grid(True, alpha=0.3)
ax.set_title("Interaktív Sigmoid: Húzogasd a w és b csúszkákat!")
ax.legend()

# Csúszkák (Sliders) helye
ax_w = plt.axes([0.15, 0.14, 0.7, 0.04])
ax_b = plt.axes([0.15, 0.07, 0.7, 0.04])

slider_w = Slider(ax_w, 'Súly (w)', -100.0, 100.0, valinit=kezdo_w)
slider_b = Slider(ax_b, 'Bias (b)', -100.0, 100.0, valinit=kezdo_b)

# Frissítés, amikor elmozdítod a csúszkát
def frissit(val):
    w = slider_w.val
    b = slider_b.val
    gorbe.set_ydata(sigmoid(x, w, b))
    if abs(w) > 0.01:
        valtopont.set_xdata([-b / w])
    fig.canvas.draw_idle()

slider_w.on_changed(frissit)
slider_b.on_changed(frissit)

plt.show()
