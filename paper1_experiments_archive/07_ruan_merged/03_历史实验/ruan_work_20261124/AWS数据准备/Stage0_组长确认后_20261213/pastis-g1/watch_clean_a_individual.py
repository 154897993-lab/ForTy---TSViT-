"""Collect each verified PASTIS A fold independently of the five-fold bundle."""
import hashlib,json,time,zipfile,subprocess
import watch_fold1_a_pdf as w

def publish(fold,data,receipt):
    digest,uri=receipt.decode().strip().split(maxsplit=1)
    assert hashlib.sha256(data).hexdigest()==digest
    a=json.loads(data)
    assert a["fold"]==a["training"]["fold"]==fold and a["training"]["group"]=="A"
    r=a["training"]
    prefix=f"给组长_PASTIS_Fold{fold}纯晴空A组"
    pdf=w.DELIVERY/(prefix+"_补测2.pdf")
    out=w.DELIVERY/(prefix+"_结果与回执.zip")
    old={}
    with zipfile.ZipFile(next(w.DELIVERY.glob("PASTIS_Table4_官方*.zip"))) as z:
        for model in ("CACstar","DualSup"):
            old[model]=json.loads(z.read(f"Fold{fold}_{model}/test_result.json"))
            assert (old[model]["patches"],old[model]["test_manifest_sha256"])==(a["patches"],a["test_manifest_sha256"])
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import fitz
    for name,fn in [("CJK","msyh.ttc"),("CJKB","msyhbd.ttc")]:
        pdfmetrics.registerFont(TTFont(name,f"C:/Windows/Fonts/{fn}",subfontIndex=0))
    c=Canvas(str(pdf),pagesize=(440,470))
    def t(x,y,s,n=11,b=False):
        c.setFillColor("#182022"); c.setFont("CJKB" if b else "CJK",n); c.drawString(x,y,str(s))
    t(25,440,f"PASTIS  /  FOLD {fold}  /  补测 2",10,True)
    t(25,405,"纯晴空 A 组正式测试",23,True)
    t(25,374,f"{a['patches']} 个测试地块 · 训练 {r['epochs_completed']} 轮 · 选中第 {r['selected_epoch']} 轮")
    t(25,351,"训练只用三日合成晴空，按晴空验证 mIoU 选模。")
    xs=[32,104,191,287,350]
    c.setFillColor("#E5F0EC"); c.roundRect(25,300,390,27,5,fill=1,stroke=0)
    for x,s in zip(xs,("模型","晴空 mIoU","真实云 mIoU","晴空 F1","真实云 F1")): t(x,309,s,10,True)
    results=[]
    for i,(g,d) in enumerate([("A 组",a),("CAC*",old["CACstar"]),("DualSup",old["DualSup"])]):
        vals=[d["views"][v][m] for m in ("miou","macro_f1") for v in ("clean","cloud")]
        results.append(vals)
        for x,s in zip(xs,[g]+[f"{v:.2%}" for v in vals]): t(x,279-i*26,s,11,i==0)
    t(25,201,"晴空为三日合成；真实云为单日有云。F1 为 Macro F1。",10)
    t(25,161,"S3 回读核验",14,True)
    t(25,137,"正式测试结果 SHA-256",9,True)
    t(25,119,digest,8)
    t(25,102,uri,7)
    t(25,76,"选中权重 SHA-256",9,True)
    t(25,58,r["checkpoint_sha256"],8)
    c.save()
    with fitz.open(pdf) as d:
        assert len(d)==1
        txt=d[0].get_text()
        assert digest in txt and all(f"{x:.2%}" in txt for x in results[0])
    with zipfile.ZipFile(out.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
        z.write(pdf,pdf.name)
        z.writestr("A_test.json",data)
        z.writestr("A_test.sha256.txt",receipt)
        z.writestr("training_receipt.json",json.dumps(r,indent=2))
        for g,v in old.items(): z.writestr(g+"_same_fold_test.json",json.dumps(v,indent=2))
    with zipfile.ZipFile(out.with_suffix(".tmp")) as z: assert z.testzip() is None
    out.with_suffix(".tmp").replace(out)
    print(fold,results[0],pdf,out,flush=True)

if __name__=="__main__":
    pending={3,4,5}
    for _ in range(600):
        for fold in sorted(pending):
            base=f"~/pastis-clean-a-eval/fold{fold}"
            try:
                r=w.l.ssh(0,f"cat {base}/A_test.sha256.txt")
                if r.returncode or not r.stdout.strip(): continue
                data=w.l.checked(w.l.ssh(0,f"cat {base}/A_test.json"),"fetch result")
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                continue
            publish(fold,data,r.stdout)
            pending.remove(fold)
        if not pending: break
        time.sleep(25)
