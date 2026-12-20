import re,sys,statistics
rows=[]
for l in open(sys.argv[1],errors="ignore"):
    if "SuperMimic iteration=" not in l: continue
    g=lambda k:(lambda m: float(m.group(1)) if m else None)(re.search(r"'%s': ([-\d.e]+)"%re.escape(k),l))
    rows.append((int(re.search(r'iteration=(\d+)',l).group(1)),g('Episode_Metrics/success_rate'),g('Episode_Metrics/would_stop_rate'),g('Imagination/imagined_reward'),g('Train/wall_seconds')))
print("iter",rows[-1][0],"wall_h",round(rows[-1][4]/3600,2))
for lo in range(0,rows[-1][0],250):
    f=lambda i:(lambda v: round(statistics.mean(v),3) if v else None)([r[i] for r in rows if lo<=r[0]<lo+250 and r[i] is not None])
    print(f"{lo:4d}-{lo+250:4d} succ {f(1)} stop {f(2)} imag {f(3)}")
