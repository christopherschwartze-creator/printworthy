# printworthy

**Drop a 3D model, get a file that is ready to print, or a plain explanation of why not.**

For models from AI generators (Meshy, Tripo, Hunyuan3D, Rodin), phone scans and downloads, which
often have holes, loose pieces, walls thinner than the nozzle or no flat side to stand on.
printworthy repairs that, turns the part so that it stands, and says exactly what it changed.
It runs on your own computer, needs no graphics card, and is free and open source (MIT).

- **Try it in the browser:** <https://huggingface.co/spaces/mechted/printworthy> (files up to 25 MB)
- **On your computer:** see [Install](#install)

![A broken axe from an image-to-3D generator, before and after the repair.](docs/images/before-after-fix.png)

## What you get

`printworthy prep model.glb` makes a folder with

- `prep.stl`: one closed solid, lying the way it should be printed;
- `prep.3mf`: the same with the settings the part needs (layer height, supports, brim) for
  PrusaSlicer, Orca and Bambu Studio. Your own printer and filament profiles stay;
- `report.md`: the verdict (PASS, WARN or FAIL), every change that was made, and the smallest size
  at which the model still prints well.

| Command | What it does |
|---|---|
| `printworthy prep FILE` | The whole thing. `prep FOLDER` does it for every model in a folder. |
| `printworthy check FILE` | Only looks and reports, changes nothing. |
| `printworthy fix FILE` | Only repairs. |
| `printworthy colour FILE` | Turns a textured model into a part painted in 2 to 16 filaments (`colour.3mf`). |
| `printworthy quote FILE --rates rates.json` | What it costs to print, from your own rates ([example](examples/rates.json.example)); a folder gives a table. |
| `printworthy reinforce FILE` | Denser infill where a load stresses the part most. |
| `printworthy multimat FILE --load-axis z` | Two materials: the rigid one where the stress is. |
| `printworthy precompensate FILE` | Bends the part against the warp that is predicted. |
| `printworthy supports FILE` | Supports only where they are needed, as volumes for PrusaSlicer. |
| `printworthy calibrate` | Fits the warp prediction to your printer, from one printed bar. |
| `printworthy app` | All the main things as a page in your browser, on your own computer. |

Useful options of `prep`: `--print-mm 80` (longest side), `--base` (stand it on a round, oval, square
or foot-shaped base), `--hollow 2` (for resin: a 2 mm wall, with drain holes), `--open` (open the
result in your slicer), `--pdf` (one page to hand over with the part), `--keep-shape` (close holes,
but do not build up thin walls). `printworthy prep -h` lists them all.

![Left: a textured model. Right: the outer lines PrusaSlicer lays down for it, in five filaments.](docs/images/colour-print.png)

*`printworthy colour`: the model, and the outer lines PrusaSlicer lays down for it, in the colour of
the filament that is loaded at that point.*

## How well does it work?

Measured in December 2026 on 115 models. The judge is a separate script
([`tests/print_grade.py`](tests/print_grade.py)) that uses nothing from printworthy: it asks
PrusaSlicer and does its own geometry checks. A part is good to print if it is one sealed solid with
nothing hanging in the air, stands on the bed, and at least 95 % of it is really extruded.

| Models | Good to print |
|---|---|
| 75 AI models (Meshy, Hunyuan3D, SF3D) at 60 mm; used during development | 75 of 75 |
| 40 random models from Thingi10K, first run without having seen them | 40 of 40 |

Half of the models keep at least 99.5 % (AI) or 100 % (Thingi10K) of their surface. Three of the 75
had walls thinner than the nozzle everywhere; those are built up to about 0.6 mm. printworthy's own
verdict agreed with the judge on all 115. In a separate test with ten open surfaces it missed one:
a 5 mm part that falls over.

With a base, 12 of 12 AI models were good to print. Hollowed with a 2 mm wall, 11 of 12 saved 39 to
73 % of the resin, and the twelfth stayed solid because hollowing gave no sound part.

**What this does not tell you**

- "Good to print" is the result of a slicer and of geometry checks. None of these parts has been printed.
- Most of these models still need supports or a brim. The files ask for them.
- Strength is a comparison between options, not a safety margin. Do not rely on it where a failure
  could hurt someone.
- Warp in millimetres is an estimate that is usually too low, until you run `printworthy calibrate`.
- `colour` and `multimat` were checked in the G-code of PrusaSlicer 2.9.6. Orca and Bambu Studio read
  the same kind of file, but their G-code has not been checked.

## Install

You need Python 3.10, 3.11 or 3.12.

```bash
pip install "printworthy[app] @ git+https://github.com/christopherschwartze-creator/printworthy.git"
printworthy app                      # opens the page at http://127.0.0.1:7860
printworthy prep model.glb           # or on the command line
```

A slicer is optional. With PrusaSlicer, Orca or Bambu Studio installed, `--open` starts it, and `quote`
needs one for weight and time. If it is not in a usual place, set `PRINTWORTHY_SLICER` to its path.

From Python:

```python
import printworthy
r = printworthy.prep("model.glb", print_mm=80, base="round")
print(r["verdict"], r["headline"], r["files"]["prep_stl"])      # never raises
```

## More

- [Worked examples](examples/README.md) with numbers, and [how it talks to slicers](docs/slicer.md)
- `split.py` cuts a part that is too big for the bed and adds pegs; `core/trust_map.py` shows which
  parts of an AI model the photo did not show. Both are for use from Python.
- [Changes](CHANGELOG.md), [licences of everything it uses](THIRD_PARTY_NOTICES.md) (nothing copyleft;
  `license_guard.py` checks that)
- To run the tests: `python tests/features.py`, `python tests/colour.py` (both need PrusaSlicer)

MIT licence. If a model comes out wrong, please open an issue and attach it if you can.
