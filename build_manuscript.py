"""Assemble, fill, renumber citations, convert to DOCX (pandoc, native OMML
equations), apply the two-column layout, and render a PDF for checking."""
import re, subprocess, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import fill

CODE = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.join(CODE, "manuscript")          # ms_part0-4.md, refs.txt, reference.docx
B = os.path.join(HERE, "build")
os.makedirs(B, exist_ok=True)
parts = [open(os.path.join(HERE, f"ms_part{i}.md")).read() for i in range(5)]
text = "\n\n".join(parts)
text = fill.fill(text).replace("/home/claude/work/runs/figs", os.path.abspath(os.path.join(fill.RUNS, "figs")))
left = re.findall(r"\{\{.+?\}\}", text, flags=re.S)
if left:
    print("UNFILLED:", left)

# ------------------------------------------------ citation renumbering
refs = {}
for line in open(os.path.join(HERE, "refs.txt")).read().splitlines():
    m = re.match(r"\[(\d+)\]\s*(.*)", line)
    if m:
        refs[int(m.group(1))] = m.group(2)
DASH = "[–-]"
def expand(m):
    a, b = int(m.group(1)), int(m.group(2))
    return ", ".join(f"[{k}]" for k in range(a, b + 1))
text = re.sub(r"\[(\d+)\]" + DASH + r"\[(\d+)\]", expand, text)
order = []
for m in re.finditer(r"\[(\d+)\]", text):
    k = int(m.group(1))
    if k in refs and k not in order:
        order.append(k)
missing = sorted(set(refs) - set(order))
if missing:
    print("UNCITED references:", missing)
newnum = {old: i + 1 for i, old in enumerate(order)}
text = re.sub(r"\[(\d+)\]", lambda m: f"[{newnum[int(m.group(1))]}]" if int(m.group(1)) in newnum else m.group(0), text)
# compress runs of consecutive citations "[3], [4], [5]" -> "[3]–[5]"
def compress(m):
    nums = [int(x) for x in re.findall(r"\d+", m.group(0))]
    if nums != sorted(nums):
        nums = sorted(nums)
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"[{nums[i]}]–[{nums[j]}]" if j - i >= 2 else ", ".join(f"[{n}]" for n in nums[i:j + 1]))
        i = j + 1
    return ", ".join(out)
text = re.sub(r"\[\d+\](?:, \[\d+\])+", compress, text)
reflist = "\n\n".join(f"::: {{custom-style=\"Reference\"}}\n[{i + 1}] {refs[o]}\n:::" for i, o in enumerate(order))
text += "\n\n# REFERENCES\n\n" + reflist + "\n"
open(os.path.join(B, "manuscript_filled.md"), "w").write(text)

# ------------------------------------------------ pandoc + layout
out1 = os.path.join(B, "ms_raw.docx")
final = os.path.join(HERE, "Agent-Based_Voltage_V14.docx")
subprocess.run(["pandoc", os.path.join(B, "manuscript_filled.md"), "-f", "markdown+tex_math_dollars+pipe_tables",
                "-o", out1, f"--reference-doc={os.path.join(HERE, 'reference.docx')}"], check=True)
subprocess.run([sys.executable, os.path.join(CODE, "postproc.py"), out1, final], check=True)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", B, final], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
pdf = os.path.join(B, "Agent-Based_Voltage_V14.pdf")
pages = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
print([l for l in pages.splitlines() if l.startswith("Pages")])
words = len(re.sub(r"\$.*?\$", "", text.split("**INDEX TERMS**")[0].split("**ABSTRACT**")[1]).split())
print("abstract words:", words)

import json as _j
_mp = os.path.join(fill.RUNS, "meta.json")
_m = _j.load(open(_mp))
_m["pages"] = [l for l in pages.splitlines() if l.startswith("Pages")][0].split()[-1]
_j.dump(_m, open(_mp, "w"), indent=1)
