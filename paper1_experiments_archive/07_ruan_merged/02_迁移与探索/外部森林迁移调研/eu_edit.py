from pathlib import Path
p=Path('eu_eval.py')
s=p.read_text().replace("key=P+'zero_v1/'+name","key=P+out.name+'/'+name").replace(" return [key,len(b)", " if name.endswith('.zip'):assert sha(s3.get_object(Bucket=B,Key=key)['Body'].read())==sha(b)\n return [key,len(b)")
s=s.replace("if k not in clear:","if out.name=='zero_v1' and k not in clear:").replace("if set(clear)!=set(K):","if out.name=='zero_v1' and set(clear)!=set(K):")
s=s.replace(" base=tuple(row['clear'][k] for k in K)"," single=out.name=='single_v1'\n if single:ims[None]=np.zeros_like(next(iter(ims.values())))\n base=(None,)*4 if single else tuple(row['clear'][k] for k in K)").replace('for code in range(1,16):','for code in range(1,1 if single else 16):').replace('([base]+[k','(([] if single else [base])+[k').replace(" add('clear',base)"," if not single:add('clear',base)").replace("  add('cloudy',b);","  add('clear' if single else 'paired_clear_all',a);add('cloudy',b);").replace(" add('multi'+str(len(multi))+'_0',base)"," if not single:add('multi'+str(len(multi))+'_0',base)")
s=s.replace("if __name__=='__main__':\n audit()\n if '--audit' in sys.argv:sys.exit()", "def run():")
s=s.replace('    result=score(p,f.result());',"""    try:stuff=f.result()
    except Exception:
     time.sleep(2);stuff=load(p)
    result=score(p,stuff);""")
s+="""
if __name__=='__main__':
 audit()
 if '--audit' in sys.argv:sys.exit()
 run()
 out=root/'single_v1';out.mkdir(exist_ok=True)
 for name in ['weights.json']:
  data=(root/'zero_v1'/name).read_bytes();(out/name).write_bytes(data);put(name,data)
 run()
"""
compile(s,str(p),'exec');p.write_text(s)
p=Path('eu_summary.py')
s=p.read_text().replace(' receipt=[]',""" if out.name=='single_v1':
  doc=out/'README.txt'
  doc.write_text(doc.read_text().replace('four all-clear SCL 4/5/6 dates','at least one all-clear SCL 4/5/6 date').replace("clear uses each site's fixed four-season reference once.","Supplementary single-date comparison only. Use the target seasonal slot, zero other slots after normalization. Each paired clear date counts once per cloud pair.").replace('multiK_J compares J cloudy seasons within sites supporting K season pairs.', 'No four-season inference in this set.'))
 receipt=[]""")
compile(s,str(p),'exec');p.write_text(s)
