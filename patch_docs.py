import re

def ask(label):
    while True:
        try:
            return float(input(f"Hours for {label}: "))
        except ValueError:
            print("  please type a number, for example 6 or 7.5")

parts = ["Part A: simulation and model audit",
         "B1: reaching (training, evaluation, ablation)",
         "Push-to-pose attempt (negative result)",
         "B2 Track 4: robust tracking (training, ablation, failure analysis)",
         "Report, videos and packaging"]
hours = [ask(p) for p in parts]
minutes = input("Minutes for one 1 M-step training run on your CPU (a number): ").strip()
fmt = lambda h: f"{h:g}"
table = "| Part | Hours |\n|---|---|\n" + "".join(f"| {p} | {fmt(h)} |\n" for p, h in zip(parts, hours)) + f"| **Total** | **{fmt(sum(hours))}** |"
ai = ("I used Claude (Anthropic) as an interactive coach throughout. It explained concepts, suggested or wrote most of the script code "
      "(environments, training, evaluation, diagnosis and video scripts) and helped interpret outputs and draft the report text. "
      "I ran every command and experiment myself on my own machine, and the numbers in this report are copied from the printed outputs "
      "of those runs. I will walk through any part of the code on the follow-up call.")
ai_readme = ("I used Claude (Anthropic) as an interactive coach: it explained concepts, suggested or wrote most of the scripts in this "
             "repository and helped interpret outputs. I ran every command and experiment myself, and the numbers in the report come from "
             "my own runs. Details are in the AI usage section of REPORT.md.")

r = open("REPORT.md", encoding="utf-8").read()
r = re.sub(r"<!-- DRAFT SKELETON.*?-->\s*", "", r, flags=re.S)
r = r.replace("<<FILL: hours per part, honestly>>", table)
r = re.sub(r"I used Claude \(Anthropic\) as an interactive coach throughout\..*?every line\.>>", lambda m: ai, r, flags=re.S)
open("REPORT.md", "w", encoding="utf-8").write(r)

m = open("README.md", encoding="utf-8").read()
m = m.replace("<<FILL: minutes on your CPU>>", f"about {minutes} minutes on my CPU")
m = re.sub(r"<<FILL: say honestly[^\n]*", lambda x: ai_readme, m)
open("README.md", "w", encoding="utf-8").write(m)

print("\nleft over '<<' markers: REPORT", r.count("<<"), " README", m.count("<<"))