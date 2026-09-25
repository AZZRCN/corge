import re, sys
d = open(sys.argv[1]).read()
m = re.search(r"summary:\s+(\d+)", d)
print(m.group(1) if m else "NA")
