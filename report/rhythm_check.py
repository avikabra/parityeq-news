import re,sys,statistics as st
t=open(sys.argv[1]).read().replace('\\$','USD')
parts=re.split(r'(?=\\section\{)',t)
for p in parts:
    if not p.strip(): continue
    b=re.sub(r'\\begin\{(equation|table|figure|proposition|corollary|theorem|assumption|definition|enumerate|lemma|proof)\}.*?\\end\{\1\}',' ',p,flags=re.S)
    b=re.sub(r'\$[^$]*\$','X',b); b=re.sub(r'\\[a-zA-Z]+\*?(\[[^]]*\])?(\{[^}]*\})?',' ',b); b=re.sub(r'[{}~]',' ',b)
    s=[x.strip() for x in re.split(r'(?<=[.?!])\s+',b) if len(x.split())>2]
    L=[len(x.split()) for x in s]
    conn=sum(1 for x in s if re.match(r'(Yet|But|However|Because|Although|Since|Still|Thus|So|Instead|Then|While|If|When|Even|Hence|Therefore|Given|As|Once|Unless|Whereas|Though)\b',x))
    simple=[x for x in s if not re.search(r'[,;:]',x)]
    rep=[(a[:40],c[:40]) for a,c in zip(s,s[1:]) if a.split()[0]==c.split()[0]]
    print(p[:30].strip(), f"n={len(s)} mean={st.mean(L):.1f} short={sum(l<=10 for l in L)/len(L):.0%} bare={len(simple)/len(s):.0%} conn={conn/len(s):.0%} rep={len(rep)}")
    if len(sys.argv)>2:
        for x in s:
            if len(x.split())<=10: print('  SHORT:',x)
        for x in simple: print('  BARE:',x[:90])
        for r in rep: print('  REP:',r)
