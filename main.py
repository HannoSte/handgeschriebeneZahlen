import tkinter as tk
import numpy as np
from PIL import Image
from datetime import datetime
import os

import torch

from neuronales_netz import check_image, n1, train

if __name__ == "__main__":
    match input("Soll ein neues Modell trainiert oder ein bestehendes geladen werden? (train/load): ").lower():
        case "train":
            epoche = int(input("Anzahl der Epochen: "))
            path = input("Pfad zum Speichern des Modells (z.B. model2.pth): ")
            train(n1, epoche, path)
            quit()

        case "load":
            model = input("Pfad zum Modell (z.B. model3.pth): ")
            if not os.path.isfile(model):
                print(f"Fehler: Datei '{model}' existiert nicht.")
                quit()
            weights = torch.load(model)
            n1.load_state_dict(weights)
            print("Modell wurde geladen")

        case _:
            print("Ungültige Eingabe. Bitte 'train' oder 'load' eingeben")
            quit()

# ── Konfiguration ────────────────────────────────────────────────────────────
GRID   = 28          # 28 × 28 Pixel
CELL   = 16          # Anzeigegröße pro Zelle in px
PAD    = 16          # Innenabstand
BG     = "#0f0f0f"
ACCENT = "#00e5ff"
BTN_BG = "#00e5ff"
BTN_FG = "#0f0f0f"

# ── Hauptfenster ─────────────────────────────────────────────────────────────
root = tk.Tk()
root.title("Digit Painter  –  28 × 28")
root.configure(bg=BG)
root.resizable(False, False)

# ── Pixel-Matrix (0 = leer, 255 = voll) ─────────────────────────────────────
pixels = [[0] * GRID for _ in range(GRID)]

# ── Canvas ───────────────────────────────────────────────────────────────────
canvas_size = GRID * CELL
canvas = tk.Canvas(root, width=canvas_size, height=canvas_size,
                   bg="#1a1a1a", highlightthickness=1,
                   highlightbackground=ACCENT, cursor="crosshair")
canvas.pack(padx=PAD, pady=(PAD, 6))

# ── Rechteck-IDs für schnelles Update ────────────────────────────────────────
rects = [[None] * GRID for _ in range(GRID)]
for r in range(GRID):
    for c in range(GRID):
        x0, y0 = c * CELL, r * CELL
        rects[r][c] = canvas.create_rectangle(
            x0, y0, x0 + CELL, y0 + CELL,
            fill="#1a1a1a", outline="#222222", width=1
        )

def _gray(v: int) -> str:
    return f"#{v:02x}{v:02x}{v:02x}"

def _paint(x: int, y: int, erase: bool = False) -> None:
    """Malt oder löscht einen Pinsel-Bereich um (x, y)."""
    col = round(x / CELL - 0.5)
    row = round(y / CELL - 0.5)
    for dr in range(-1, 2):
        for dc in range(-1, 2):
            r, c = row + dr, col + dc
            if 0 <= r < GRID and 0 <= c < GRID:
                dist = abs(dr) + abs(dc)
                if erase:
                    pixels[r][c] = 0
                    color = "#1a1a1a"
                else:
                    val = 255 if dist == 0 else (180 if dist == 1 else 80)
                    pixels[r][c] = max(pixels[r][c], val)
                    color = _gray(pixels[r][c])
                canvas.itemconfig(rects[r][c], fill=color)

# ── Maus-Events ──────────────────────────────────────────────────────────────
_erasing = False

def on_press(e):
    global _erasing
    _erasing = (e.num == 3)
    _paint(e.x, e.y, _erasing)

def on_drag(e):
    _paint(e.x, e.y, _erasing)

canvas.bind("<ButtonPress-1>",   on_press)
canvas.bind("<B1-Motion>",       on_drag)
canvas.bind("<ButtonPress-3>",   on_press)
canvas.bind("<B3-Motion>",       on_drag)

# ── Info-Label ───────────────────────────────────────────────────────────────
tk.Label(root, text="Linke Maustaste: malen  •  Rechte Maustaste: löschen",
         bg=BG, fg="#555555", font=("Courier", 9)).pack(pady=(0, 8))

# ── Button-Leiste ─────────────────────────────────────────────────────────────
btn_frame = tk.Frame(root, bg=BG)
btn_frame.pack(padx=PAD, pady=(0, PAD), fill="x")

def clear_canvas():
    for r in range(GRID):
        for c in range(GRID):
            pixels[r][c] = 0
            canvas.itemconfig(rects[r][c], fill="#1a1a1a")

def send_image():
    arr = np.array(pixels, dtype=np.uint8)          # shape (28, 28)

    # PNG speichern: Graustufen
    img = Image.fromarray(arr, mode="L")
    os.makedirs("images", exist_ok=True)
    fname = datetime.now().strftime("digit_input_%Y%m%d_%H%M%S.png")
    out_path = os.path.join("images", fname)
    img.save(out_path)

    print("28×28 Pixel-Array gesendet")
    print(f"PNG gespeichert als: {out_path}")


    check_image(out_path)

style_clear = dict(bg="#1a1a1a", fg=ACCENT, activebackground="#222",
                   activeforeground=ACCENT, relief="flat",
                   font=("Courier", 11, "bold"), bd=0,
                   highlightthickness=1, highlightbackground=ACCENT,
                   padx=14, pady=8, cursor="hand2")

style_send  = dict(bg=BTN_BG, fg=BTN_FG, activebackground="#00bcd4",
                   activeforeground=BTN_FG, relief="flat",
                   font=("Courier", 11, "bold"), bd=0,
                   padx=14, pady=8, cursor="hand2")

tk.Button(btn_frame, text="⌫  Löschen", command=clear_canvas,
          **style_clear).pack(side="left", expand=True, fill="x", padx=(0, 6))

tk.Button(btn_frame, text="▶  Senden",  command=send_image,
          **style_send).pack(side="left", expand=True, fill="x")

if __name__ == "__main__":
    root.mainloop()
