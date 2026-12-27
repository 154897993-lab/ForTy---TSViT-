import hashlib,io,json,statistics,time,zipfile,subprocess
import fitz
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
import watch_fold1_a_pdf as w

name="PASTIS_A_fivefold"
base="~/pastis-clean-a-eval/"
for _ in range(600):
 try:
  r=w.l.ssh(0,f"cat {base}{name}.sha256.txt")
  if not r.returncode and r.stdout.strip():
   payload=w.l.checked(w.l.ssh(0,f"cat {base}{name}.zip"),"fivefold")
   receipt=r.stdout
   break
 except (OSError,RuntimeError,subprocess.TimeoutExpired):
  pass
 time.sleep(30)
else:
 raise TimeoutError("No verified fivefold receipt")
digest=receipt.decode().split()[0]
assert hashlib.sha256(payload).hexdigest()==digest
rows=[]
with zipfile.ZipFile(io.BytesIO(payload)) as z:
 assert z.testzip() is None
 for fold in range(1,6):
  raw=z.read(f"fold{fold}/A_test.json")
  assert hashlib.sha256(raw).hexdigest()==z.read(f"fold{fold}/A_test.sha256.txt").decode().split()[0]
  a=json.loads(raw)
  assert a["training"]["fold"]==fold and a["training"]["group"]=="A"
  vals=[]
  for metric in ("miou","macro_f1"):
   for view in ("clean","cloud"):
    v=a["views"][view]; cm=v["confusion"]; ratios=[]
    for i in range(1,19):
     n=sum(cm[i]); m=sum(r[i] for r in cm); tp=cm[i][i]
     if n: ratios.append(tp/(n+m-tp) if metric=="miou" else 2*tp/(n+m))
    assert abs(statistics.mean(ratios)-v[metric])<1e-10
    vals.append(v[metric])
  rows.append((fold,a["patches"],a["training"]["selected_epoch"],vals))
assert sum(x[1] for x in rows)==2433
pdf=w.DELIVERY/"给组长_PASTIS纯晴空A组_五折补测.pdf"
pdfmetrics.registerFont(TTFont("CJK","C:/Windows/Fonts/msyh.ttc",subfontIndex=0))
pdfmetrics.registerFont(TTFont("CJKB","C:/Windows/Fonts/msyhbd.ttc",subfontIndex=0))
c=Canvas(str(pdf),pagesize=(480,525))
def t(x,y,s,n=11,b=False):
 c.setFont("CJKB" if b else "CJK",n); c.drawString(x,y,str(s))
t(25,485,"PASTIS 纯晴空 A 组：五折测试",22,True)
t(25,455,"2,433 个测试地块 · 仅用晴空训练 · 按晴空验证选模")
t(25,430,"晴空为三日合成，真实云为单日；F1 为 Macro F1。")
xs=[25,71,135,196,269,346,409]
for x,s in zip(xs,("折","地块","选中轮","晴空 mIoU","真实云 mIoU","晴空 F1","真实云 F1")): t(x,392,s,9,True)
for i,(fold,num,ep,vals) in enumerate(rows):
 for x,s in zip(xs,(fold,num,ep,*[f"{v:.2%}" for v in vals])): t(x,362-i*28,s,10)
for i,fun in enumerate((statistics.mean,statistics.stdev)):
 t(25,211-i*26,("五折均值","样本标准差")[i],11,True)
 for x,col in zip(xs[3:],zip(*(row[3] for row in rows))): t(x,211-i*26,f"{fun(col):.2%}",10,True)
t(25,132,"S3 原始五折结果包已回读核验 · SHA-256",11,True)
t(25,109,digest,8)
t(25,75,"各折测试 JSON 与 S3 回执见压缩包。本补测独立于原 Table 4。",10)
c.save()
with fitz.open(pdf) as d:
 assert len(d)==1 and digest in d[0].get_text()
 d[0].get_pixmap().save(pdf.with_suffix(".preview.png"))
out=pdf.with_name("给组长_PASTIS纯晴空A组_五折结果与回执.zip")
tmp=out.with_suffix(".tmp")
with zipfile.ZipFile(io.BytesIO(payload)) as src,zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
 for n in src.namelist(): z.writestr(n,src.read(n))
 z.writestr(pdf.name,pdf.read_bytes())
 z.writestr(name+".zip",payload)
 z.writestr(name+".sha256.txt",receipt)
with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
tmp.replace(out)
print(pdf,out,sep=chr(10))
