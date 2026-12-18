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

#: line ranges of tests/test_camlab.py, 1-based and inclusive; the second number may be None for
#: "to the end". A range may only begin where the code below it needs nothing but `fails`.
PARTS = [(1, 194), (195, 242), (243, 278), (279, 303), (304, None)]

def tail(part):
    return (
        "\nprint()\n"
        "if fails:\n"
        "    print(\"%d failure(s) in part " + str(part) + ": \" % len(fails) + \", \".join(fails))\n"
        "    sys.exit(1)\n"
        "print(\"part " + str(part) + ": all checks passed\")\n"
    )


def source_for(part):
    lines = open(SCRIPT).read().splitlines(True)
    first_check = next(i for i, line in enumerate(lines) if line.startswith("check("))
    header = "".join(lines[:first_check])
    # a later part can need an import made below the first check; imports are idempotent and cheap,
    # so every top-level one goes into every part's header
    header += "".join(line for line in lines
                      if line.startswith("import ") or line.startswith("from "))
    a, b = PARTS[part - 1]
    body = "".join(lines[a - 1:(len(lines) if b is None else b)])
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
    print("part %d: %d checks, %d failures, %.1fs" % (part, oks, len(fails), time.time() - t0))
    for line in fails:
        print("   ", line)
    if proc.returncode != 0:
        print(proc.stderr.strip()[-800:])
    return proc.returncode == 0, oks, len(fails)


def main(argv):
    wanted = None
    if "--part" in argv:
        wanted = int(argv[argv.index("--part") + 1])
    total = ok_total = fail_total = unverified = 0
    bad = False
    for part in range(1, len(PARTS) + 1):
        if wanted is not None and part != wanted:
            continue
        good, oks, nfails = run(part)
        total += 1
        ok_total += oks
        fail_total += max(nfails, 0)
        unverified += 1 if nfails < 0 else 0
        bad = bad or not good
    print()
    print("%d part(s), %d checks passed, %d failures, %d unverified"
          % (total, ok_total, fail_total, unverified))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
