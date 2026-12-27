import eu_eval as e, tempfile,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(e.root))
import eu_summary
e.put=lambda *a:None
e.E.predict=lambda a:np.ones((9,len(a),272,272),bool)
for folder in ['zero_v1','single_v1']:
 e.out=Path(tempfile.mkdtemp())/folder;e.out.mkdir()
 p=e.plan()
 x,r=next(iter(p.items()))
 b=e.score(r,e.load(r));print(folder,x,len(b['metrics']))
 fake={}
 for i in range(25):
  b['group']=str(i);fake[str(i)]={}
  (e.out/(str(i)+'.json')).write_text(e.json.dumps(b))
 eu_summary.finish(e.out,fake,e.names,e.put)
 print('MOCK_PASS',folder)
