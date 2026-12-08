import sys
from pathlib import Path
from PIL import Image, ImageDraw
files = sys.argv[2:]; cols = int(sys.argv[1]); s = 256
rows = (len(files) + cols - 1) // cols
sheet = Image.new("RGB", (cols * s, rows * s), "white")
for i, f in enumerate(files):
    sheet.paste(Image.open(f).convert("RGB").resize((s, s)), ((i % cols) * s, (i // cols) * s))
sheet.save("work/sheet.jpg", quality=85)
