"""Run the check script in parts, so every check can be run inside one command window.

`test_camlab.py` is a linear script, not a set of independent tests: it builds state and each block
uses what the block above it left behind. That is why it cannot simply be run "from here on" - a
later line can need a name an earlier line defined. `PARTS` is the list of line ranges the script
splits at, and each range starts only where everything below it needs nothing but `fails`.

    python3 tests/parts.py            # every part, each in its own process
    python3 tests/parts.py --part 2   # one part

A part is a line range of the file, so running all the parts runs every line exactly once. That is
what makes a green run of all the parts the same claim as a green run of the whole file.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "tests", "test_camlab.py")

#: where each part starts, as the exact first line of a top-level block in tests/test_camlab.py.
#: Anchors rather than line numbers: an edit above a boundary moves every number below it, and a
#: range that then cuts a statement in half fails with a SyntaxError that says nothing about the
#: real problem. A part may only start where the code below it needs nothing but the check helper
#: and the failure list.
PARTS = [
    "# --- the camera model",                                    # 1, the top of the file
    "# Drop one early view before injecting scatter in a later one",   # 2
    "# the board the fit is given has to be the board that was rendered",  # 3
    "# chromatic aberration: no lens in the renderer",           # 4
    "# the renderer's quantisation claim, with a spread behind it",   # 5
    "# a fifth distortion term the fit does not have",           # 6
    "# vignetting: the cosine-fourth law",                       # 7
    "# --- a wide lens, and what breaks first",                   # 8
    "# --- the locator's patch radius: an assumption nobody swept",  # 9
    "# the rate estimated from the images, instead of handed to the correction",  # 10
    "# --- where the wide framing stops: the placement stage, not the distortion model",  # 11
    "# --- a finite exposure: the smear the renderer did not have",  # 12
    "# --- where the detection margin ends, and why the fall-off does not spend it",  # 13
    "# --- the page, and the markdown a section run prints",  # 14
    "# --- the read-out chain: a pedestal and a converter, priced against each other",  # 15
    "# --- the dark current, which is a pedestal until its spread is large",  # 16
    "# --- defocus: the smear a lens leaves with the camera standing still",  # 17
    "# --- the fisheye model, which is the term the section above said was missing",  # 18
]

def tail(part):
    return (
        "\nprint()\n"
        "if fails:\n"
        "    print(\"%d failure(s) in part " + str(part) + ": \" % len(fails) + \", \".join(fails))\n"
        "    sys.exit(1)\n"
        "print(\"part " + str(part) + ": all checks passed\")\n"
    )


def boundaries():
    """Line indices where each part starts, from the anchors."""
    lines = open(SCRIPT).read().splitlines(True)
    starts = []
    for anchor in PARTS:
        hits = [i for i, line in enumerate(lines) if line.startswith(anchor)]
        if len(hits) != 1:
            raise SystemExit("anchor %r matches %d lines, it must match exactly one"
                             % (anchor, len(hits)))
        starts.append(hits[0])
    if starts != sorted(starts):
        raise SystemExit("the anchors are not in file order")
    return lines, starts


def source_for(part):
    lines, starts = boundaries()
    first_check = next(i for i, line in enumerate(lines) if line.startswith("check("))
    header = "".join(lines[:first_check])
    # a later part can need an import made below the first check; imports are idempotent and cheap,
    # so every top-level one goes into every part's header
    header += "".join(line for line in lines
                      if line.startswith("import ") or line.startswith("from "))
    a = starts[part - 1]
    b = starts[part] if part < len(starts) else len(lines)
    body = "".join(lines[a:b])
    return header + ("PART = %d\n" % part) + body + tail(part)


#: a part that runs longer than this is reported as unverified rather than as a pass: a range that
#: does not fit one command window has to be split further before it can be trusted
PART_TIMEOUT_S = 110


def run(part):
    t0 = time.time()
    path = os.path.join(ROOT, "tests", "_part_%d.py" % part)
    with open(path, "w") as fh:
        fh.write(source_for(part))
    try:
        proc = subprocess.run([sys.executable, "-u", path],
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=PART_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.unlink(path)
        print("part %d: UNVERIFIED - did not finish in %d s, split the range further"
              % (part, PART_TIMEOUT_S))
        return False, 0, -1
    os.unlink(path)
    out = proc.stdout.strip().splitlines()
    oks = sum(1 for line in out if line.startswith("ok"))
    fails = [line for line in out if line.startswith("FAIL")]
    crashed = proc.returncode != 0 and not fails
    print("part %d: %d checks, %d failures%s, %.1fs" % (
        part, oks, len(fails), ", CRASHED before it finished" if crashed else "",
        time.time() - t0))
    for line in fails:
        print("   ", line)
    if proc.returncode != 0:
        print(proc.stderr.strip()[-800:])
    return proc.returncode == 0, oks, len(fails)


def main(argv):
    wanted = None
    if "--part" in argv:
        wanted = int(argv[argv.index("--part") + 1])
    total = ok_total = fail_total = unverified = crashed_total = 0
    bad = False
    for part in range(1, len(PARTS) + 1):
        if wanted is not None and part != wanted:
            continue
        good, oks, nfails = run(part)
        total += 1
        ok_total += oks
        fail_total += max(nfails, 0)
        unverified += 1 if nfails < 0 else 0
        crashed_total += 1 if (not good and nfails == 0) else 0
        bad = bad or not good
    print()
    print("%d part(s), %d checks passed, %d failures, %d unverified, %d crashed"
          % (total, ok_total, fail_total, unverified, crashed_total))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
