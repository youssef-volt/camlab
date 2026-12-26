"""The demo page: what this repository's own commands print, as one file that opens from the repo.

Nothing is recomputed here. Each section runs the command the README quotes and collects its
output, so the page cannot disagree with the README by a formula - it is the README's commands,
printed into a file. The overview figure and the accuracy figure are copied in beside it.

The sections are separate sweeps, and together they run past one command window. So each section can
be built on its own and kept in ``results/page/``, and the page is assembled once the last one lands.
The count is ``len(SECTIONS)`` and nothing here restates it, because a hand-written seven outlived
the seven by three sections and the procedure in the README stopped working:

    rm -rf results/page                  # clear it first: nothing is reused from an earlier run
    python3 tools/make_page.py --only 1  # one section per window, in order
    ...
    python3 tools/make_page.py --only 11 # the last one assembles docs/index.html

``results/page/`` is scratch and is not committed, so the page cannot be rebuilt from a stored copy
of itself: every section is a command that was run again. Running without ``--only`` builds whatever
is missing and then assembles, which is the one-window form when the whole thing fits.
"""
import os
import shutil
from html import escape as html_escape
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(HERE, "docs")
FRAGMENTS = os.path.join(HERE, "results", "page")
SECTIONS = [
    (["calibrate", "--views", "8", "--noise", "0.005"], "One calibration, beside the true camera"),
    (["bench", "--only", "noise"], "What the reading noise costs"),
    (["bench", "--only", "views"], "How many views the calibration needs"),
    (["bench", "--only", "tilt"], "A steep view, and where the labeller stops"),
    (["bench", "--only", "tiltfail"], "Which gate a steep view fails at"),
    (["bench", "--only", "ridge"], "The k1/k2 trade-off, and why k2 wanders"),
    (["bench", "--only", "render"], "What the renderer's own quantisation costs"),
    (["bench", "--only", "readout"], "The read-out chain, and which of its two faults costs"),
    (["bench", "--only", "fpn"], "The fixed pattern, which no number of frames removes"),
    (["bench", "--only", "dark"], "The dark current, which is a pedestal until its spread is large"),
    (["bench", "--only", "widefield"],
     "The field this bench can reach, and what stops it"),
]
CSS = ("body{font-family:system-ui,sans-serif;max-width:48rem;margin:2rem auto;padding:0 1rem;"
       "line-height:1.5;color:#16181d}h1{font-size:1.6rem}h2{font-size:1.1rem;margin-top:2rem}"
       "table{border-collapse:collapse;width:100%;font-size:.9rem;margin:1rem 0}"
       "th,td{border-bottom:1px solid #e3e5ea;padding:.35rem .5rem;text-align:right}"
       "th:first-child,td:first-child{text-align:left}img{max-width:100%}")


def md_to_html(md):
    out, rows = [], [line for line in md.strip().splitlines()
                     if line.strip() and not line.strip().startswith("<!--")]
    if not rows:
        return ""
    out.append("<table><thead><tr>")
    for cell in rows[0].strip("|").split("|"):
        out.append("<th>%s</th>" % cell.strip())
    out.append("</tr></thead><tbody>")
    for row in rows[2:]:
        out.append("<tr>")
        for cell in row.strip("|").split("|"):
            out.append("<td>%s</td>" % cell.strip())
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def blocks(text):
    out, table, prose = [], [], []

    def flush_table():
        if table:
            out.append(md_to_html("\n".join(table)))
            table.clear()

    def flush_prose():
        if prose:
            out.append("<p>%s</p>" % " ".join(prose))
            prose.clear()

    for line in text.splitlines():
        if line.startswith("|"):
            flush_prose()
            table.append(line)
        elif line.strip():
            flush_table()
            prose.append(line.strip())
        else:
            flush_table()
    flush_table()
    flush_prose()
    return out


def fragment_path(index):
    return os.path.join(FRAGMENTS, "section_%02d.html" % (index + 1))


def build_section(index):
    """Run one section's command and keep the HTML it prints, so the page can be built in windows."""
    argv, title = SECTIONS[index]
    out = subprocess.run([sys.executable, "-m", "camlab"] + argv, cwd=HERE,
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit("camlab %s failed: %s" % (" ".join(argv), out.stderr.strip()[:200]))
    html = ["<h2>%s</h2><p><code>python3 -m camlab %s</code></p>" % (title, " ".join(argv))]
    if argv[0] == "calibrate":
        # this command prints one line of key-value pairs rather than a table, so it goes in
        # as it prints rather than being run together into a paragraph
        html.append("<pre>%s</pre>" % html_escape(out.stdout.strip()))
        html.append("<img src='accuracy.png' alt='corner error and the calibration it produces'>")
    else:
        html.extend(blocks(out.stdout))
    os.makedirs(FRAGMENTS, exist_ok=True)
    with open(fragment_path(index), "w") as fh:
        fh.write("\n".join(html) + "\n")
    tables = sum(1 for line in html if line.startswith("<table>"))
    print("section %d/%d built: python3 -m camlab %s (%d table%s)"
          % (index + 1, len(SECTIONS), " ".join(argv), tables, "" if tables == 1 else "s"))


def assemble():
    missing = [i for i in range(len(SECTIONS)) if not os.path.exists(fragment_path(i))]
    if missing:
        raise SystemExit("section(s) %s have not been built yet: run --only for each, in order"
                         % ", ".join(str(i + 1) for i in missing))
    os.makedirs(DOCS, exist_ok=True)
    html = ["<!doctype html><meta charset='utf-8'><title>camlab</title><style>%s</style>" % CSS,
            "<h1>camlab</h1>",
            "<p>Calibrate a camera from checkerboard views, then score the answer against the camera "
            "the images were rendered with. Every number below is printed by the command above it.</p>",
            "<img src='overview.svg' alt='a square grid as the lens draws it, beside the measured errors'>"]
    for index in range(len(SECTIONS)):
        with open(fragment_path(index)) as fh:
            html.append(fh.read().rstrip("\n"))
    with open(os.path.join(DOCS, "index.html"), "w") as fh:
        fh.write("\n".join(html) + "\n")
    src = os.path.join(HERE, "results", "accuracy.png")
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(DOCS, "accuracy.png"))
    print("wrote docs/index.html from %d sections" % len(SECTIONS))


def main(argv):
    if "--only" in argv:
        wanted = int(argv[argv.index("--only") + 1])
        if not 1 <= wanted <= len(SECTIONS):
            raise SystemExit("--only takes a section number from 1 to %d" % len(SECTIONS))
        build_section(wanted - 1)
        if all(os.path.exists(fragment_path(i)) for i in range(len(SECTIONS))):
            assemble()
        return 0
    for index in range(len(SECTIONS)):
        if not os.path.exists(fragment_path(index)):
            build_section(index)
    assemble()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
