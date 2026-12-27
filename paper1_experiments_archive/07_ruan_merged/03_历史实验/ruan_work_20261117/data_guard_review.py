"""Data-only guard proposals from a complete official split, never model outcomes."""
from pathlib import Path
import csv,json,hashlib,math,time
import numpy as np

POLICY={
 'version':'ruan-official-pool-guard-proposal-v1-20261117',
 'status':'PROPOSED_FOR_JOINT_PROTOCOL_REVIEW_NOT_EXECUTION_RELEASE',
 'method':'reproducible uniform without-replacement subsets from the corresponding complete official split',
 'sizes':{'train':3000,'validation':500},'draws':2000,'reference_seed':20261117,
 'lower_quantile':0.025,'upper_quantile':0.975,
 'lower_quantile_method':'lower','upper_quantile_method':'higher',
 'positive_class_floor':'class present in full pool -> minimum1 containing sample and1 labeled pixel',
 'lower_fields':['all8class_containing_samples','all8class_labeled_pixels','planted_covered_grids'],
 'upper_fields':['planted_max_grid_sample_share','planted_containing_sample_fraction'],
 'interpretation':'descriptive random-subset reference limits; not model confidence intervals or significance claims',
 'candidate_values_used_to_set_guards':False,'model_results_read':False,'official_test_accessed':False,
 'freeze_requires':'actual numeric values and joint pre3000 confirmation before P2',
 'replacement_seed':20261116,'replacement_streams':['train_add','train_remove','val_add','val_remove']}
NAMES=['natural','planted','tree_crops','other_vegetation','built','water','ice','bare']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_suffix(p.suffix+'.part');q.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');q.replace(p)
def read_rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def arrays(rows):
 ids=np.asarray([int(r['sample_id']) for r in rows],np.int64)
 if len(set(ids.tolist()))!=len(ids):raise ValueError('Duplicate source IDs')
 counts=np.asarray([[int(r['px_c'+str(c)]) for c in range(9)] for r in rows],np.int64)
 if (counts<0).any() or not np.all(counts.sum(1)==16384):raise ValueError('Invalid class counts')
 grids=np.asarray([r['grid_id'] for r in rows])
 order=np.argsort(ids,kind='stable');ids=ids[order];counts=counts[order];grids=grids[order]
 _,grid_codes=np.unique(grids,return_inverse=True)
 return ids,counts[:,1:],grid_codes
def metrics(counts,grids,indices):
 x=counts[indices];support=(x>0).sum(0);pixels=x.sum(0);planted=x[:,1]>0
 if planted.any():
  _,ns=np.unique(grids[indices][planted],return_counts=True)
  covered=len(ns);maxshare=float(ns.max()/ns.sum())
 else:covered=0;maxshare=None
 return {'samples':support.astype(int).tolist(),'pixels':pixels.astype(int).tolist(),
 'planted_grids':covered,'planted_max_grid_share':maxshare,'planted_sample_share':float(planted.mean())}
def derive(counts,grids,size,split,policy):
 if len(counts)<size:raise ValueError('Pool smaller than proposed subset')
 seed=int.from_bytes(hashlib.sha256((str(policy['reference_seed'])+'|guard_reference_'+split).encode()).digest()[:8],'little')
 rng=np.random.Generator(np.random.PCG64(seed));initial=rng.bit_generator.state
 sampled=[]
 for _ in range(policy['draws']):sampled.append(metrics(counts,grids,rng.choice(len(counts),size,replace=False)))
 lo=lambda x:float(np.quantile(x,policy['lower_quantile'],method=policy['lower_quantile_method']))
 hi=lambda x:float(np.quantile(x,policy['upper_quantile'],method=policy['upper_quantile_method']))
 present=(counts>0).any(0)
 lower_samples=[max(int(present[c]),int(lo([v['samples'][c] for v in sampled]))) for c in range(8)]
 lower_pixels=[max(int(present[c]),int(lo([v['pixels'][c] for v in sampled]))) for c in range(8)]
 positive_shares=[v['planted_max_grid_share'] for v in sampled if v['planted_max_grid_share'] is not None]
 if not present[:3].all() or not positive_shares:raise ValueError('Official pool cannot support forest-three evaluation')
 guards={'samples_min':dict(zip(NAMES,lower_samples)),'pixels_min':dict(zip(NAMES,lower_pixels)),
 'planted_grids_min':max(1,int(lo([v['planted_grids'] for v in sampled]))),
 'planted_max_grid_share':hi(positive_shares),
 'planted_sample_share_max':max(1/size,hi([v['planted_sample_share'] for v in sampled]))}
 return guards,{'algorithm':'numpy.Generator(PCG64)','numpy_version':np.__version__,
 'seed':seed,'initial_state':initial,'final_state':rng.bit_generator.state,'draws':len(sampled)}
def evaluate(observed,guards):
 checks=[]
 for c,name in enumerate(NAMES):
  for field,key in [('samples','samples_min'),('pixels','pixels_min')]:
   checks.append({'criterion':name+'_'+key,'observed':observed[field][c],
      'threshold':guards[key][name],'comparison':'>=','passed':bool(observed[field][c]>=guards[key][name])})
 for field,key,comparison in [('planted_grids','planted_grids_min','>='),
       ('planted_max_grid_share','planted_max_grid_share','<='),('planted_sample_share','planted_sample_share_max','<=')]:
  value=observed[field];threshold=guards[key]
  passed=value is not None and (value>=threshold if comparison=='>=' else value<=threshold)
  checks.append({'criterion':key,'observed':value,'threshold':threshold,'comparison':comparison,'passed':bool(passed)})
 return checks
def compute(root,split,out,policy):
 if split not in ('train','validation'):raise ValueError('Official test is sealed')
 root=Path(root);out=Path(out)
 if out.exists():raise FileExistsError('Use a new guard review version')
 audit=root/(split+'_population_audit')
 proof=json.loads((audit/'completion.json').read_text())
 expected=160191 if split=='train' else 19661
 if proof['samples']!=expected or proof['split_counts']!={split:expected} or proof['official_test_accessed'] is not False:
  raise ValueError('A complete independently audited official split is required')
 table=audit/('official_'+split+'_metadata.csv')
 if sha(table)!=proof['outputs'][table.name]:raise ValueError('Official pool metadata hash mismatch')
 source_rows=read_rows(table)
 if len(source_rows)!=expected or any(r['split']!=split for r in source_rows):raise ValueError('Pool scope mismatch')
 ids,counts,grid_codes=arrays(source_rows)
 guards,rng=derive(counts,grid_codes,policy['sizes'][split],split,policy)
 out.mkdir(parents=True)
 # The guard values are written before reading candidate values.
 save(out/'numeric_guards_PROPOSED.json',{'split':split,'pool_samples':expected,'policy':policy,
  'official_pool_sha256':sha(table),'numeric_guards':guards,'rng':rng,'frozen':False,'P2_allowed':False})
 candidate=root/'candidate_reference/sample_statistics.csv'
 selected=[r for r in read_rows(candidate) if r['split']==split]
 if len(selected)!=policy['sizes'][split]:raise ValueError('Candidate size differs from planned fixed size')
 chosen=[int(r['sample_id']) for r in selected]
 if len(set(chosen))!=len(chosen):raise ValueError('Duplicate candidate ID')
 lookup={int(sid):i for i,sid in enumerate(ids)}
 indices=np.asarray([lookup[sid] for sid in chosen],np.int64)
 observed=metrics(counts,grid_codes,indices);checks=evaluate(observed,guards);passed=all(v['passed'] for v in checks)
 with (out/'candidate_guard_checks.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
 streams={}
 for name in policy['replacement_streams']:
  tag=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')
  generator=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261116,tag])))
  streams[name]={'algorithm':'PCG64','seed_sequence_entropy':[20261116,tag],'state':generator.bit_generator.state,'consumed':False}
 result={'status':'GUARD_PROPOSAL_COMPUTED_KEEP_CANDIDATE_IDS' if passed else 'GUARD_PROPOSAL_COMPUTED_SELECTION_REQUIRES_WORK',
  'split':split,'pool_samples':expected,'candidate_samples':len(chosen),'all_checks_passed':passed,
  'replacement_needed_under_proposal':not passed,'replacements_performed':False,
  'candidate_ids_sha256':hashlib.sha256('\n'.join(map(str,sorted(chosen))).encode()).hexdigest(),
  'source_table_sha256':sha(table),'candidate_reference_sha256':sha(candidate),
  'numeric_guards_sha256':sha(out/'numeric_guards_PROPOSED.json'),
  'candidate_read_after_guard_values_written':True,'manifest_seed':20261116,'named_streams':streams,
  'frozen':False,'execution_allowed':False,'official_test_accessed':False,
  'failing_criteria':[v['criterion'] for v in checks if not v['passed']]}
 save(out/'completion.json',result)
 return result
