# STEAM Lab Print Shop

Parametric 3D-print generators for a school STEAM lab's **Bambu Lab P2S**.
Describe what you want, run a script, get print-ready STL/3MF files,
a preview image, and step-by-step print notes. Everything is designed to
print **without supports** and **without an AMS** (multi-color via one
manual filament swap), with multi-color 3MF files for AMS users too.

## What's here

| Generator | What it makes |
|---|---|
| `models/name_plaque.py` | Two-color name plaque (bubble outline, raised letters, optional icon + subtitle) and a slotted desk stand |
| `models/semi_truck.py` | Long-nose semi + 53' dry-van trailer, ~30 cm long. Push-in wheels, working kingpin/fifth wheel |
| `models/steam_letters.py` | Giant STEAM letters (24 cm each, one print per letter) packed with subject icons, plus word labels; keyholes for hanging |
| `models/atom_model.py` | Bohr-model atom board (23 cm) with push-on protons, neutrons and electrons; any element H to Ar; wall keyholes or shelf stand |
| `models/simple_machines.py` | Six working simple machines: lever with movable fulcrum, ramp, doorstop wedge, threaded bolt + nut, windlass, pulley |
| `models/pi_skyline.py` | Pi skyline wall tiles: each building has as many floors as its digit of pi; add tiles to keep going |
| `models/paper_plane_trophy.py` | Paper Plane Challenge trophies (1st/2nd/3rd): plane on a flight trail, base + plaque |
| `models/medals.py` | Flat challenge medals with ribbon slot, event icon and curved text; any event/place |
| `models/trophies.py` | Standing 1st/2nd/3rd trophies for six challenges: stepped podium base, column, 3D topper, plaque |
| `models/weather_goose.py` | Dress-Up Goose: biggest one-piece goose the P2S can print (~25 cm), grass stand, 31 peg-on clothes for 5 kinds of weather + 7 special days, 12 cards (occasion pieces live in `models/goose_occasions.py`) |

## Setup (once)

```bash
./setup.sh
```

Previews need Node.js with Playwright (`npm i -g playwright && npx playwright install chromium`).
Without them, add `--no-render`.

## Examples

```bash
.venv/bin/python models/name_plaque.py --name "Ms. Rivera" --subtitle "Room 12" --icon apple
.venv/bin/python models/name_plaque.py --name "Sra. Hernández" --font titan --icon star --icon-side both --plate-color purple --letter-color yellow
.venv/bin/python models/name_plaque.py --name "Mrs. Washington-|Rodriguez"   # "|" = two lines
.venv/bin/python models/name_plaque.py --name "Mrs. Orozco" --font fredoka --icon heart --icon-pop 1.2 --plate-color red --letter-color white   # red heart with white outline (2 swaps)
.venv/bin/python models/semi_truck.py
.venv/bin/python models/semi_truck.py --side-text "WORLD'S BEST DAD"
```

Run any script with `--help` for every option. Output lands in `output/<job>/`:

- `*.stl`: combined model (single color, or one color change)
- `*__multicolor.3mf`: one part per color for AMS (answer **Yes** to "load as a single object with multiple parts")
- `*__<part>.stl`: each color separately
- `preview-*.png`, `PRINT_NOTES.md`: what it looks like and exactly how to print it

Fonts: `lilita` (default), `luckiest`, `titan`, `bungee`, `fredoka` (all SIL Open Font License).
Colors: `black white silver gray red orange yellow green blue navy purple pink gold` or `#RRGGBB`.

## Using it with Claude Code

`CLAUDE.md` turns Claude into the lab's print-shop agent. Open this folder in
Claude Code (or put it in a GitHub repo and start a Claude Code session on it)
and ask in plain English, e.g. *"Make a name plaque for Mr. Lee, Room 14,
with a star"* or *"Design a pencil cup with our school name"*. Claude reuses
a generator or writes a new one, checks the preview, and hands back the files.

## Public gallery

`docs/` is a small website (GitHub Pages) that shows off what the lab makes.
`docs/gallery.json` holds the projects; `docs/index.html` displays them.

```bash
.venv/bin/python -m printshop.gallery add entry.json                         # add a project
.venv/bin/python -m printshop.gallery photo semi-truck photo.jpg --caption "Done!"   # add a real photo
.venv/bin/python -m printshop.gallery list
```

It's public, so no student names or student faces.
