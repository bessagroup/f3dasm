# Documentation figures

This file gives the rules for the figures of the documentation site. Read it before you add, change or remove a figure.

## Where the figures come from

The Python package `docs/figures/` makes every figure of the site. Each figure is two SVG files in `docs/figures/svg/`: `<id>-light.svg` and `<id>-dark.svg`. The SVGs are committed. Nobody edits an SVG by hand.

- `style.py` holds the colors, the line widths, the fonts, the shapes of the core objects and the SVG writer.
- There is one module for each page, for example `concepts.py` or `quickstart.py`. A module registers each figure with the `@figure("<id>")` decorator. The decorated function takes a `Theme` and returns a matplotlib `Figure`.
- `__init__.py` lists the page modules in `PAGE_MODULES`.
- A figure that more than one page uses has one id. The module of the first page in the plan makes it, and the other pages link to the same SVGs.

Run these commands from the repository root:

```bash
python -m docs.figures                  # write all SVGs
python -m docs.figures --only block     # write some figures
python -m docs.figures --png /tmp/prev  # also write PNG previews to look at
python -m docs.figures --check          # write nothing, exit 1 if an SVG is stale
python -m docs.figures --pdf /tmp/pdf   # write print PDFs, not the SVGs
```

## PDFs for print

Other documents, for example a dissertation, use the same figures in print. `--pdf DIR` writes one `<id>.pdf` for each figure to `DIR`. It does not write or change the SVGs. A PDF uses the light theme and embeds its fonts as TrueType (`pdf.fonttype: 42`), so that the text stays text.

These options change only the PDFs:

- `--width IN` sets the largest width in inches. A plot that is wider gets a new layout at this width, with the same font sizes. A diagram that is wider is scaled down as a whole. Its text gets smaller by the same factor, because a diagram is drawn in inches.
- `--font NAME` and `--mono-font NAME` set the text font and the code font. The defaults are DejaVu Sans and DejaVu Sans Mono. Math text uses the text font.
- `--font-file FILE ...` adds font files that are not installed. Use static font files (one file for each weight). Matplotlib reads only the default weight of a variable font, so that bold text prints in the regular weight.
- `--font-scale K` multiplies every font size by `K`.
- `--accent COLOR` replaces the amber accent, for example `--accent '#00a6d6'`. The tool derives the accent fill and the accent text from this color in the same way for every color. The fill is 22 % of the accent on white. The text keeps the hue of the accent and gets darker until its contrast with white is at least 4.5:1, so that it stays readable. Without `--accent`, the PDFs use the amber of the site.

For each figure, the command prints the smallest font size in the PDF. If you include the PDF at 100 % (in LaTeX, `\includegraphics` without a width), that is the printed size. For example:

```bash
python -m docs.figures --pdf ../thesis/figures/f3dasm --width 5 \
    --font Roboto --mono-font "Roboto Mono" \
    --font-file ~/fonts/Roboto-*.ttf ~/fonts/RobotoMono-*.ttf
```

### Print mode: fixed text sizes

A shrunk diagram has small text: a diagram of 7.2 in at 5 in has notes of 5 pt. `--font-size PT` turns on the print mode. In the print mode, the text sizes are fixed in points and nothing is scaled after the drawing:

- `--font-size PT` is the primary size: box titles, labels and other text that is `FS` or larger in the documentation figure.
- `--small-font-size PT` is the secondary size: notes, code and small labels, which are smaller than `FS`. The default is `--font-size`.
- `--width IN` is necessary. A plot gets a new layout at this width. A diagram is drawn by its print layout at this width.
- `--margin IN` trims the empty space above and below a diagram. The PDF keeps `IN` inches between the drawing and its top and bottom edges, so that all diagrams have the same band. The width does not change. A plot keeps its layout.

A print layout is a second function for a diagram, registered with `@print_layout("<id>")` in the module of the page. It takes the theme and the width in inches, and it draws the diagram for that width with the fixed sizes. Use the `FS` and `FS_SMALL` roles of `style.py`: the print mode turns them into the two sizes. `Canvas.measure()` and `Canvas.fit_x()` give the width of a text, so that a layout can make room for it. A print layout can use more height, fewer words or a different arrangement than the documentation figure. It does not change the SVGs.

The print mode skips a diagram that has no print layout. For each figure, it also lists the text that leaves the figure or overlaps other text. The command exits 1 if it skipped a figure or found such text. The print layouts are made for one font and one width. If you change the font or the width, look at the PDFs again.

```bash
python -m docs.figures --pdf ../thesis/figures/f3dasm --width 5.0197 \
    --font Erewhon --font-file fonts/*.ttf \
    --font-size 10 --small-font-size 9 --margin 0.05 \
    --only data-driven-process block-composition
```

## Make sure that a rerun gives the same bytes

The CI job `docs-figures` runs `python -m docs.figures --check`. The job fails if a committed SVG differs from the new output. These rules keep the output stable:

- `style.py` stores text as paths, sets `svg.hashsalt` and removes the date and the creator from the SVG metadata. Do not change these settings.
- A plot that runs f3dasm code uses fixed seeds. If the page code has no seed, the figure module gives one and the caption says "one run".
- A plot of a scipy run passes the values through `stable()` from `style.py` before it plots them. Fixed seeds are not sufficient for these runs: a scipy optimizer with a numerical gradient gives results that differ in the last bits on a different CPU, because OpenBLAS selects its kernels by CPU. `stable()` rounds to 4 significant digits. On a log scale, give it a `floor` below the visible range.
- The exact package versions are in `docs/figures/constraints.txt`. Matplotlib, numpy, scipy and optuna change the output between versions. If you change a version there, run `python -m docs.figures` again and commit the new SVGs in the same commit.

## Kinds of figures

- A diagram explains a concept. It is drawn with the `Canvas` class of `style.py`.
- A plot shows what the code of a page produces. The figure module runs the same code as the page, with the same seeds, and plots the result.

## Style

The figures are greyscale. Amber is the only accent color. Use amber for the one thing that the figure is about, and for nothing else.

Each core object has one shape on every page:

| Object | Shape | `Canvas` method |
|---|---|---|
| `Domain` | a square box with two axes inside | `domain()` |
| `ExperimentData` | a table with input, output and `job_status` columns | `table()`, or `data_icon()` when it is small |
| `Block` | a rounded box with an input and an output arrow | `block()` |
| `Pipeline` | a chain of steps: square boxes with a thick left edge | `step()` |

`domain()` draws sample dots with `points=DOMAIN_POINTS`, so that every Domain icon looks the same. `stages()` draws a whole study as one row of steps between two `data_icon()`s: each step has the name of a stage and, below it, the method of the study.

One line style has one meaning on every page:

| Line | Meaning |
|---|---|
| solid line with a head | `ExperimentData` moves along it (`kind="flow"`) |
| dashed line with a head | a call, a job submission or a one-time step, with no data (`kind="control"`). The head is solid. |
| dotted line without a head | a relation such as "defines", "contains" or "maps to" (`kind="relation"`) |

Other rules:

- Write code names, such as `job_status` or `.loop(n)`, in the monospace font (`mono=True`).
- Use the sizes of `style.py`: `FS` for text, `FS_SMALL` for notes, `LW` for outlines and arrows.
- Make a diagram 6 to 7.5 inches wide. Do not put a title in the figure. The caption is the title.
- Plots have a transparent background, no top or right spine, and labels on both axes.

## Put a figure on a page

Every figure has alt text and a caption. The alt text says what the figure shows, for a reader who cannot see it. The caption is one sentence. Use the same markup in Markdown pages and in the Markdown cells of notebooks. The path is relative to the page:

```html
<figure markdown="span">
  ![Alt text that says what the figure shows.](figures/svg/block-light.svg#only-light)
  ![Alt text that says what the figure shows.](figures/svg/block-dark.svg#only-dark)
  <figcaption>One sentence.</figcaption>
</figure>
```

The suffixes `#only-light` and `#only-dark` tell Material for MkDocs to show only the version of the current theme. `docs/_static/custom_css.css` keeps the figure inside the text column.

In a notebook, put the figure in a new Markdown cell directly under the code cell that it shows.

Commit the notebooks with their outputs, because the site does not run them. Run them with `python -m docs.figures.notebooks`, which runs every notebook except `cluster.ipynb` and `usehydra.ipynb`, and removes the stderr outputs. The stderr outputs are warnings with local paths in them. The CI job runs the same command.

## Add or remove a figure

The list of figures comes from the plan `plans/f3dasm-docs-illustrations` in the box vault. Do not add or remove a figure without a decision from the maintainer.

1. Add the function to the module of the page, with `@figure("<id>")`.
2. If the module is new, add it to `PAGE_MODULES` in `__init__.py`.
3. Run `python -m docs.figures --png <dir>` and look at both PNG previews.
4. Add the markup to the page.
5. Commit the module, the two SVGs and the page together.

If you remove a figure, delete its two SVGs. `--check` fails on an SVG that no figure makes.
