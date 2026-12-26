"""Makes hard.png, a page of small print with a table of random numbers, and hard.json, questions with answers. Needs Pillow."""
import json, random
from PIL import Image, ImageDraw, ImageFont
r = random.Random(4090)
F = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
big, small, tiny = (ImageFont.truetype(F, s) for s in (24, 15, 13))
im = Image.new('RGB', (1120, 1120), 'white'); d = ImageDraw.Draw(im)
d.text((30, 18), 'Harbour depot: units moved per week', fill='black', font=big)
cols = ['Item'] + [f'W{i}' for i in range(1, 13)]
names = ['Anchor', 'Buoy', 'Cleat', 'Dinghy', 'Ensign', 'Fender', 'Gaff', 'Halyard', 'Impeller', 'Jib', 'Keel bolt', 'Lantern', 'Mast', 'Net', 'Oar', 'Pulley', 'Quoin', 'Rudder', 'Shackle', 'Tiller', 'Upright', 'Valve', 'Winch', 'Yoke']
table = {n: [r.randint(100, 9999) for _ in range(12)] for n in names}
x = lambda c: 30 + (0 if c == 0 else 110 + (c - 1) * 79)
for c, t in enumerate(cols): d.text((x(c), 62), t, fill='black', font=small)
for i, n in enumerate(names):
    y = 86 + i * 25
    if i % 2: d.rectangle((24, y - 3, 1096, y + 21), fill=(238, 241, 246))
    for c, t in enumerate([n] + table[n]): d.text((x(c), y), str(t), fill='black', font=small)
towns = ['Ardmore', 'Belcaro', 'Corran', 'Dunvale', 'Eskby', 'Fairlow', 'Glenock', 'Hythe']
notes = []
for i in range(20):
    code = ''.join(r.choice('ABCDEFGHJKLMNPRSTUVWXYZ') for _ in range(2)) + str(r.randint(1000, 9999))
    town, kilos, day = r.choice(towns), r.randint(11, 989), r.randint(1, 28)
    notes.append((code, town, kilos, day))
    d.text((30, 706 + i * 20), f'{i + 1}. Parcel {code} left for {town} on the {day}. of March, weighing {kilos} kilograms, and was signed for by clerk {r.randint(10, 99)}.', fill=(40, 40, 40), font=tiny)
im.save('hard.png')
asks = [(f'How many units of {n} were moved in week {w}? Answer with the number only.', str(table[n][w - 1])) for n, w in (('Gaff', 7), ('Rudder', 11), ('Buoy', 3), ('Yoke', 12), ('Mast', 5), ('Keel bolt', 9))]
for i in (3, 8, 13, 18): asks.append((f'How many kilograms did parcel {notes[i][0]} weigh? Answer with the number only.', str(notes[i][2])))
for i in (5, 15): asks.append((f'What is the code of the parcel in line {i + 1} of the small print? Answer with the code only.', notes[i][0]))
json.dump([{'ask': a, 'answer': b} for a, b in asks], open('hard.json', 'w'), indent=1)
