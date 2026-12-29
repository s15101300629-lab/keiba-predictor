import re,html,itertools,json
def cells(f):
    t=open(f,'rb').read(); t=t.decode('euc_jp','replace') if b'euc-jp' in t[:3000].lower() else t.decode('utf-8','replace')
    return t
def txt(f):
    t=re.sub(r'(?s)<(script|style).*?</\1>','',cells(f)); t=re.sub(r'</t[dh]>|</tr>|<br[^>]*>',' | ',t)
    return re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>',' ',t)))
def grid(s):
    out={};cur=None
    toks=re.findall(r'(?<![\d.,])(\d{1,2}) \| --> |(?<![\d.,])(\d{1,2}) \| (?=\d{1,2} \| -->)|([\d,]+\.\d)',s)
    k=None
    for m in re.finditer(r'(\d{1,2}) \|(?: (?=\d{1,2} \| -->))|(?:-->) (\d{1,2}) \| ([\d,]+\.\d)',s):
        if m[1]: k=int(m[1])
        elif m[2]: out[(k,int(m[2]))]=float(m[3].replace(',',''))
    return out
def parse(f):
    s=txt(f); s=re.sub(r'\s*\|\s*(\|\s*)*',' | ',s)
    # 形: "a | b | --> b | odds"
    out={};k=None
    for m in re.finditer(r'(?:(\d{1,2}) \| )?(\d{1,2}) \| --> (\d{1,2}) \| ([\d,]+\.\d)',s):
        if m[1]: k=int(m[1])
        if m[2]==m[3] and k: out[tuple(sorted((k,int(m[2]))))]=float(m[4].replace(',',''))
    return out
q={}
raw=re.sub(r'<!--.*?-->','',''); 
q=parse('/tmp/tk/od_b4.html'); T={}
for j in range(1,16):
    for (a,b),v in parse(f'/tmp/tk/t{j}.html').items(): T[tuple(sorted((j,a,b)))]=v
print(len(q),105,len(T),455, sum(1/v for v in q.values()),sum(1/v for v in T.values()))
P=lambda D:{k:(1/v)**1.09/sum((1/x)**1.09 for x in D.values()) for k,v in D.items()}
Q,R=P(q),P(T)
for k in [(5,8),(5,11),(5,14),(8,11),(5,7),(5,12),(3,5)]: print('馬連',k,q[k],round(Q[k]*100,1))
for k in [(5,8,11),(5,8,14),(5,8,12),(5,7,8),(3,5,8),(5,6,8),(5,11,14),(5,11,12),(3,5,11),(5,7,11)]: print('3連複',k,T.get(k),round(R.get(k,0)*100,1))
print('5と8が3着内',round(100*sum(v for k,v in R.items() if 5 in k and 8 in k),1),'5',round(100*sum(v for k,v in R.items() if 5 in k),1),'8',round(100*sum(v for k,v in R.items() if 8 in k),1))
def sim(name,uma,tri,wide=0):
    # 3連複の確率×(どの2頭が1・2着か: 馬連確率で按分)
    tot=sum(uma.values())+sum(tri.values())+wide; hit=ge=ev=0
    for k,p in R.items():
        prs=list(itertools.combinations(k,2)); w=[Q[x] for x in prs]
        for x,ww in zip(prs,w):
            pay=uma.get(x,0)*q[x]+tri.get(k,0)*T[k]+(wide*1.8 if 5 in k and 8 in k else 0); pp=p*ww/sum(w)
            ev+=pp*pay; hit+=pp*(pay>0); ge+=pp*(pay>=tot)
    print(name,tot,'当たる',round(hit*100),'元返し以上',round(ge*100),'回収見込み',round(ev/tot*100))
old={(5,8,11):100,(5,8,14):100,(5,7,8):100,(3,5,8):100}
sim('前の案',{(5,8):300},old,300)
sim('A',{(5,8):400,(5,11):200},{(5,8,14):100,(5,8,12):100,(5,7,8):100,(3,5,8):100})
sim('B',{(5,8):400,(5,11):200,(5,14):200},{(5,7,8):100,(3,5,8):100})
sim('C',{(5,8):300,(5,11):200,(5,14):100},{(5,8,14):100,(5,8,12):100,(5,7,8):100,(3,5,8):100})
sim('D',{(5,8):300,(5,11):200},{(5,8,11):300,(5,7,8):100,(3,5,8):100})
