"""The demo page: what this repository's own commands print, as one file that opens from the repo.

Nothing is recomputed here. Each section runs the command the README quotes and collects its
output, so the page cannot disagree with the README by a formula - it is the README's commands,
printed into a file. The overview figure and the accuracy figure are copied in beside it.
"""
import os
import shutil
from html import escape as html_escape
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(HERE, "docs")
SECTIONS = [
    (["calibrate", "--views", "8", "--noise", "0.005"], "One calibration, beside the true camera"),
    (["bench", "--only", "noise"], "What the reading noise costs"),
    (["bench", "--only", "views"], "How many views the calibration needs"),
    (["bench", "--only", "tilt"], "A steep view, and where the labeller stops"),
    (["bench", "--only", "tiltfail"], "Which gate a steep view fails at"),
    (["bench", "--only", "ridge"], "The locator's patch radius"),
    (["bench", "--only", "render"], "What the renderer's own quantisation costs"),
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


def main():
    os.makedirs(DOCS, exist_ok=True)
    html = ["<!doctype html><meta charset='utf-8'><title>camlab</title><style>%s</style>" % CSS,
            "<h1>camlab</h1>",
            "<p>Calibrate a camera from checkerboard views, then score the answer against the camera "
            "the images were rendered with. Every number below is printed by the command above it.</p>",
            "<img src='overview.svg' alt='a square grid as the lens draws it, beside the measured errors'>"]
    for argv, title in SECTIONS:
        out = subprocess.run([sys.executable, "-m", "camlab"] + argv, cwd=HERE,
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit("camlab %s failed: %s" % (" ".join(argv), out.stderr.strip()[:200]))
        html.append("<h2>%s</h2><p><code>python3 -m camlab %s</code></p>"
                    % (title, " ".join(argv)))
        if argv[0] == "calibrate":
            # this command prints one line of key-value pairs rather than a table, so it goes in
            # as it prints rather than being run together into a paragraph
            html.append("<pre>%s</pre>" % html_escape(out.stdout.strip()))
        else:
            html.extend(blocks(out.stdout))
        if argv[0] == "calibrate":
            html.append("<img src='accuracy.png' alt='corner error and the calibration it produces'>")
    with open(os.path.join(DOCS, "index.html"), "w") as fh:
        fh.write("\n".join(html) + "\n")
    src = os.path.join(HERE, "results", "accuracy.png")
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(DOCS, "accuracy.png"))
    print("wrote docs/index.html")


if __name__ == "__main__":
    main()
