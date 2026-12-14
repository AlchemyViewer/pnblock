"""BC6H's mode tables, transcribed from the Khronos Data Format
Specification 1.4, chapter 20.2, and checked two ways.

Run with `python -I bc6h_tables.py SPEC`, where SPEC is a folder holding
the text of chapters 18 to 20 as `dfs-chapters-18-20.txt` and the ARB
extension as `ARB_texture_compression_bptc.txt`. It:

1. Transcribes table 134 (each mode's transform, partition bits, endpoint
   bits and delta bits) and table 135 (each mode's fields in block order).
2. Expands table 135 to a variable and a bit for each of the block's bits
   0 to 81, and holds it bit by bit to tables 136 and 137, which give that
   expansion explicitly. The index bits those tables show for the modes of
   one subset are held to the chapter's formula for their offsets.
3. Holds tables 134 and 135 to the ARB extension's Table.MF and Table.F,
   whose format strings leave out the partition bits: they are the five
   bits after the last field there.
4. Checks that every variable's bits are each set once, to the widths
   table 134 gives, and that the fields end at bit 82 (two subsets) or 65
   (one).
5. Prints the Rust tables of `src/bc6h/tables.rs`, and the expansion of
   tables 136 and 137 its tests hold the tables to.
"""

import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    sys.exit("usage: python -I bc6h_tables.py SPEC")
SPEC = Path(sys.argv[1])
# The text has no-break spaces between words of a heading.
DFS = (SPEC / "dfs-chapters-18-20.txt").read_text(encoding="utf-8").replace("\u00a0", " ")
ARB = (SPEC / "ARB_texture_compression_bptc.txt").read_text(encoding="utf-8")
sys.stdout.reconfigure(newline="\n")

# The modes in the tables' order.
ORDER = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15]

# The variables, as the Rust tables number them.
VARS = ["M", "PB"] + [f"{c}{e}" for e in range(4) for c in "RGB"]
VAR_ID = {name: n for n, name in enumerate(VARS)}

failures = []


def check(condition, message):
    if not condition:
        failures.append(message)


def section(text, start, end):
    a = text.index(start)
    b = text.index(end, a)
    return text[a:b]


# ---- Table 134 -------------------------------------------------------------

t134 = section(DFS, "Table 134. Endpoint and partition", "The data for the compressed blocks")
cells = [c.strip() for c in t134.split("|")]
# The rows start after the header's last cell.
cells = cells[cells.index("Bits per texel block (total)") + 1 :]
modes134 = {}
i = 0
while i < len(cells):
    if re.fullmatch(r"\d+", cells[i]):
        number = int(cells[i])
        transformed, pb, epb, delta, mode_bits, ep_total, delta_total = cells[i + 1 : i + 8]
        epb_t = tuple(int(x) for x in re.findall(r"\d+", epb))
        delta_t = tuple(int(x) for x in re.findall(r"\d+", delta)) if delta != "-" else None
        modes134[number] = dict(
            transformed=transformed == "✓",
            partition_bits=int(pb),
            epb=epb_t,
            delta=delta_t,
            mode_bits=int(mode_bits),
            endpoint_total=int(ep_total),
            delta_total=int(delta_total),
        )
        i += 8
    else:
        i += 1
check(list(modes134) == ORDER, f"table 134's modes: {list(modes134)}")
for n, m in modes134.items():
    # The totals count E0 alone as endpoint bits where the others are
    # deltas from it, and every endpoint where they are not.
    ends = 4 if m["partition_bits"] else 2
    check(len(set(m["epb"])) == 1, f"mode {n}: endpoint bits differ by channel")
    stored = 1 if m["delta"] else ends
    check(m["endpoint_total"] == stored * 3 * m["epb"][0], f"mode {n}: endpoint total")
    deltas = (ends - 1) * sum(m["delta"]) if m["delta"] else 0
    check(m["delta_total"] == deltas, f"mode {n}: delta total")
    check(m["transformed"] == (m["delta"] is not None), f"mode {n}: transform and deltas")
    check(m["mode_bits"] == (2 if n < 2 else 5), f"mode {n}: mode bits")

# ---- Table 135 -------------------------------------------------------------

t135 = section(DFS, "Table 135. Block descriptions", "Indices are read in the same way")
t135 = t135.split("Block description | ", 1)[1]
entries = re.findall(r"(\d+)\s*\n \| (.*?)\n \| ", t135, flags=re.S)
TOKEN = re.compile(r"^(M|PB|[RGB][0-3])(\d+)(?:\.\.(\d+))?$")


def parse_token(token):
    """A field `va..b` (or `va`) of table 135, whose subscripts the text
    gives as plain digits: a colour variable's first digit is its
    endpoint."""
    m = TOKEN.match(token)
    if not m:
        raise ValueError(token)
    name, a, b = m.group(1), int(m.group(2)), m.group(3)
    b = a if b is None else int(b)
    return name, a, b


fields135 = {}
for number, text in entries:
    tokens = [t.strip() for t in " ".join(text.split()).split(",")]
    fields135[int(number)] = [parse_token(t) for t in tokens]
check(list(fields135) == ORDER, f"table 135's modes: {list(fields135)}")


def expand(fields):
    """Each block bit's (variable, bit), from fields in block order: a
    field va..b puts its first bit into v's bit b, its next into the bit
    one nearer a, and so on to a, whichever of a and b is the larger."""
    bits = []
    for name, a, b in fields:
        step = 1 if a >= b else -1
        for k in range(abs(a - b) + 1):
            bits.append((name, b + step * k))
    return bits


exp135 = {n: expand(f) for n, f in fields135.items()}

# ---- Tables 136 and 137 ----------------------------------------------------

t136 = section(DFS, "Table 136. Interpretation of lower bits", "Table 137.")
t137 = section(DFS, "Table 137. Interpretation of upper bits", "Table 136 and Table 137 show")


def parse_bits(table):
    body = table.split("\nBit\n", 1)[1]
    rows = {}
    # A row: its bit number, then a cell a mode.
    for m in re.finditer(r"^(\d+)[  ]*\n((?: \|[^\n]*\n){14}) \|", body, flags=re.M):
        bit = int(m.group(1))
        rows[bit] = [c[3:].strip() for c in m.group(2).splitlines()]
    header = re.split(r"\n\d+[  ]*\n", body, maxsplit=1)[0]
    columns = [int(x) for x in re.findall(r" \| (\d+)", header)]
    return columns, rows


cols136, rows136 = parse_bits(t136)
cols137, rows137 = parse_bits(t137)
check(cols136 == ORDER, f"table 136's columns: {cols136}")
check(cols137 == ORDER, f"table 137's columns: {cols137}")
rows = {**rows136, **rows137}
check(sorted(rows) == list(range(82)), f"tables 136 and 137 rows: {sorted(rows)}")

CELL = re.compile(r"^(M|PB|[RGB][0-3])(\d+)$")
INDEX = re.compile(r"^IB(\d),(\d)(\d)$")


def one_subset_index(bit):
    """The pixel and bit of the index bit at block bit `bit`, for a mode
    of one subset, by the chapter's formula: 65 for pixel 0's bit 0, and
    65 + 4 * p - 1 for pixel p's otherwise."""
    if bit < 68:
        return 0, bit - 65
    p = (bit - 65 + 1) // 4
    return p, bit - (65 + 4 * p - 1)


tab = {n: [] for n in ORDER}
for bit in range(82):
    for n, cell in zip(ORDER, rows.get(bit, ["?"] * 14)):
        mm = re.match(r"^M(\d): ([01])$", cell)
        if mm:
            k, v = int(mm.group(1)), int(mm.group(2))
            check((n >> k) & 1 == v, f"mode {n} bit {bit}: {cell}")
            tab[n].append(("M", k))
            continue
        mm = CELL.match(cell)
        if mm:
            tab[n].append((mm.group(1), int(mm.group(2))))
            continue
        mm = INDEX.match(cell)
        if mm:
            x, y, k = int(mm.group(1)), int(mm.group(2)), int(mm.group(3))
            check(n in (3, 7, 11, 15), f"mode {n} bit {bit}: an index in a mode of two subsets")
            check(one_subset_index(bit) == (x + 4 * y, k), f"mode {n} bit {bit}: {cell}")
            tab[n].append(("IB", x + 4 * y, k))
            continue
        failures.append(f"mode {n} bit {bit}: cannot read {cell!r}")
        tab[n].append(("?",))

for n in ORDER:
    width = 82 if fields135[n][-1][0] == "PB" else 65
    check(len(exp135[n]) == width, f"mode {n}: table 135 has {len(exp135[n])} bits")
    for bit in range(82):
        want = tab[n][bit]
        have = exp135[n][bit] if bit < len(exp135[n]) else ("IB",)
        if want[0] == "IB":
            check(have[0] == "IB", f"mode {n} bit {bit}: 135 {have}, 136/137 {want}")
        else:
            check(have == want, f"mode {n} bit {bit}: 135 {have}, 136/137 {want}")

# ---- The ARB extension -----------------------------------------------------

mf = section(ARB, "    Table.MF", "    MN: Mode number")
arb_modes = {}
for line in mf.splitlines():
    m = re.match(r"^\s+(\d+)\s+([01])\s+(\d)\s+(\d+)\s+\{(\d+), (\d+), (\d+)\}", line)
    if m:
        n = int(m.group(1))
        arb_modes[n] = dict(
            transformed=m.group(2) == "1",
            partition_bits=int(m.group(3)),
            epb=int(m.group(4)),
            delta=(int(m.group(5)), int(m.group(6)), int(m.group(7))),
        )
check(list(arb_modes) == ORDER, f"Table.MF's modes: {list(arb_modes)}")
for n in ORDER:
    a, k = arb_modes[n], modes134[n]
    check(a["transformed"] == k["transformed"], f"mode {n}: transform, ARB and DFS")
    check(a["partition_bits"] == k["partition_bits"], f"mode {n}: partition bits")
    check(a["epb"] == k["epb"][0], f"mode {n}: endpoint bits")
    # Table.MF lists the other endpoints' widths under "Delta Bits" for
    # the untransformed modes too, where table 134 has none.
    want = k["delta"] if k["delta"] else k["epb"]
    check(a["delta"] == want, f"mode {n}: delta bits {a['delta']} against {want}")

tf = section(ARB, "    Table.F", "Issues")
arb_fields = {}
current = None
for line in tf.splitlines()[3:]:
    m = re.match(r"^ {4}(\d+) +(m\[.*)$", line)
    if m:
        current = int(m.group(1))
        arb_fields[current] = m.group(2).strip()
    elif current is not None and line.strip():
        arb_fields[current] += line.strip()
ARB_TOKEN = re.compile(r"^([mrgb])(\d)?\[(\d+)(?::(\d+))?\]$")
arb_exp = {}
for n, text in arb_fields.items():
    fields = []
    for token in text.split(","):
        m = ARB_TOKEN.match(token.strip())
        if not m:
            failures.append(f"Table.F mode {n}: cannot read {token!r}")
            continue
        name = "M" if m.group(1) == "m" else m.group(1).upper() + m.group(2)
        a = int(m.group(3))
        b = a if m.group(4) is None else int(m.group(4))
        fields.append((name, a, b))
    if arb_modes[n]["partition_bits"]:
        fields.append(("PB", 4, 0))
    arb_exp[n] = expand(fields)
check(list(arb_exp) == ORDER, f"Table.F's modes: {list(arb_exp)}")
for n in ORDER:
    check(arb_exp.get(n) == exp135[n], f"mode {n}: Table.F and table 135 differ")

# ---- Each variable's bits ---------------------------------------------------

for n in ORDER:
    m = modes134[n]
    subsets = 2 if m["partition_bits"] else 1
    want = {"M": m["mode_bits"]}
    if subsets == 2:
        want["PB"] = 5
    for e in range(2 * subsets):
        for c, ch in enumerate("RGB"):
            want[f"{ch}{e}"] = m["epb"][c] if e == 0 or not m["delta"] else m["delta"][c]
    seen = {}
    for name, bit in exp135[n]:
        seen.setdefault(name, []).append(bit)
    check(set(seen) == set(want), f"mode {n}: variables {sorted(seen)}")
    for name, bits in seen.items():
        check(
            sorted(bits) == list(range(want.get(name, -1))),
            f"mode {n}: {name} has bits {sorted(bits)}",
        )

if failures:
    for f in failures:
        print("FAIL", f, file=sys.stderr)
    sys.exit(1)

print("// Tables 134 to 137 and Table.MF and Table.F agree on every mode.")
print()

# ---- Rust ------------------------------------------------------------------

print("// tables.rs: MODES, a row a mode in the tables' order.")
for n in ORDER:
    m = modes134[n]
    delta = m["delta"] if m["delta"] else m["epb"]
    print(
        f"    mode({n}, {str(m['transformed']).lower()}, {m['partition_bits']}, "
        f"{m['epb'][0]}, [{delta[0]}, {delta[1]}, {delta[2]}]),"
    )
print()
print("// tables.rs: FIELDS, table 135.")
for n in ORDER:
    parts = [f"f({name}, {a}, {b})" for name, a, b in fields135[n]]
    print(f"    // Mode {n}.")
    print("    &[" + ", ".join(parts) + "],")
print()
print("// tables/tests.rs: BITS, tables 136 and 137: 16 * variable + bit, 255 for")
print("// an index bit.")
for n in ORDER:
    codes = [255 if cell[0] == "IB" else 16 * VAR_ID[cell[0]] + cell[1] for cell in tab[n]]
    print(f"    // Mode {n}.")
    print("    [" + ", ".join(str(c) for c in codes) + "],")

# ---- Runs, for the fast decoder ----------------------------------------------

print()
print("// Runs: bits that lie together in the block and in the variable.")
most = {}
for n in ORDER:
    runs = []
    for bit, (name, b) in enumerate(exp135[n]):
        last = runs[-1] if runs else None
        if last and last[0] == name and last[2] + last[3] == b and last[1] + last[3] == bit:
            last[3] += 1
        else:
            runs.append([name, bit, b, 1])
    per = {}
    for name, *_ in runs:
        per[name] = per.get(name, 0) + 1
    for name, k in per.items():
        most[name] = max(most.get(name, 0), k)
    print(f"// mode {n}: {len(runs)} runs; " + ", ".join(f"{k}:{v}" for k, v in per.items() if v > 1))
print("// most runs a variable: " + ", ".join(f"{k}:{v}" for k, v in most.items()))
