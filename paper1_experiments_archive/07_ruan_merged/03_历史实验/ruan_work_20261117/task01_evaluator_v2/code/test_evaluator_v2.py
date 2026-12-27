"""Independent small numerical examples and failure tests; no scientific data."""
from pathlib import Path
import copy,json,tempfile,sys,time
import numpy as np
import torch
torch.set_num_threads(2)
from common import sha,save_json,write_csv,checked_file
from contracts_v2 import GROUPS,TRAINING_FILES,validate_provenance,reject_duplicate_keys
from metrics_v2 import confusion,summarize,boundary_band,score_regions
from scenes_v2 import load_scene_rows
from evaluate_v2 import load_model
from vendor.forest_unet import ForestUNet

RESULTS=[]
def test(name,fn):
    begin=time.perf_counter();fn();RESULTS.append({'case':name,'status':'PASS','seconds':time.perf_counter()-begin})
def must_fail(fn,errors=(ValueError,)):
    try:fn()
    except errors:return
    raise AssertionError('Invalid input was accepted')

def normal():
    cm=np.zeros((9,9),np.int64)
    for c in range(1,9):cm[c,c]=10
    s=summarize(cm)
    assert s['valid_classes']==8 and s['miou']==1 and s['forest_macro_f1']==1
    assert s['f1']==[1.0]*8
def absent():
    cm=np.zeros((9,9),np.int64);cm[1,1]=10;cm[2,1]=10
    s=summarize(cm)
    assert s['valid_classes']==2 and s['forest_macro_f1'] is None and s['planted_f1']==0
    assert s['f1'][2:] == [None]*6
    assert abs(s['macro_f1']-1/3)<1e-14
    json.dumps(s,allow_nan=False)
def planted_absent():
    cm=np.zeros((9,9),np.int64);cm[1,1]=7;cm[3,3]=4
    s=summarize(cm);assert s['planted_f1'] is None and s['forest_macro_f1'] is None
def empty():
    s=summarize(np.zeros((9,9),np.int64));assert s['valid_classes']==0 and s['macro_f1'] is None and s['miou'] is None
    assert s['f1']==[None]*8 and s['na_reason']=='empty_region'
def ignored_and_abstention():
    y=np.array([[0,1],[2,3]],np.uint8);p=np.array([[8,0],[2,3]],np.uint8)
    cm=confusion(p,y);assert cm.sum()==3 and cm[1,0]==1 and cm[0].sum()==0
    s=summarize(cm);assert s['f1'][:3]==[0,1,1] and s['forest_macro_f1']==2/3
def region_partition():
    y=np.tile(np.array([0,1,2,3,4,5,6,7,8,1,2,3],np.uint8),(12,1))
    p=y.copy();p[:,3]=1
    masks=np.zeros((4,12,12),bool);masks[0,:,2:7]=True;masks[3,4:8,:]=True
    cm=score_regions(p,y,masks)
    assert set(cm)=={'whole','boundary','cloud','noncloud'}
    assert np.array_equal(cm['whole'],cm['cloud']+cm['noncloud'])
    assert cm['whole'].sum()==(y!=0).sum()
def boundary_reference():
    y=np.ones((12,12),np.uint8);y[:,6:]=2;y[7,4]=0
    edges=set()
    for r in range(12):
        for c in range(12):
            for dr,dc in [(1,0),(0,1)]:
                a,b=r+dr,c+dc
                if a<12 and b<12 and y[r,c]>0 and y[a,b]>0 and y[r,c]!=y[a,b]:edges.update([(r,c),(a,b)])
    expected=np.zeros(y.shape,bool)
    for r in range(12):
        for c in range(12):
            near_edge=any(abs(r-a)<=2 and abs(c-b)<=2 for a,b in edges)
            near_unknown=np.any(y[max(0,r-2):r+3,max(0,c-2):c+3]==0)
            expected[r,c]=near_edge and not near_unknown and y[r,c]>0
    assert np.array_equal(expected,boundary_band(y))
def aggregate_not_tile_mean():
    a=np.zeros((9,9),np.int64);b=a.copy();a[1,1]=100;b[1,2]=1
    pooled=summarize(a+b)['f1'][0]
    assert pooled>0.99 and pooled != (summarize(a)['f1'][0]+summarize(b)['f1'][0])/2

def main():
    for name,fn in [('all_classes_supported',normal),('absent_class_is_null_and_macro_supported_only',absent),
                    ('planted_absent_forest_is_null',planted_absent),('empty_region_all_null',empty),
                    ('GT_unknown_ignored_prediction_unknown_is_FN',ignored_and_abstention),
                    ('four_regions_cloud_union_and_partition',region_partition),('boundary_independent_reference',boundary_reference),
                    ('aggregate_CM_not_average_tile_F1',aggregate_not_tile_mean)]:test(name,fn)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);runtime=root/'runtime.json';save_json(runtime,{'data':{'manifest_sha256':'a'*64}})
        sources={name:'b'*64 for name in TRAINING_FILES}
        sources.update({'ruan_vendor/vendor/cloud_haze.py':'c'*64,'ruan_vendor/src/training_clouds.py':'d'*64})
        sources['forest_unet.py']='e'*64
        c={'training_seeds':[20261113],'scope':'s1-interface','data':{'manifest_sha256':'a'*64},
           'scenes':{'manifest_sha256':'f'*64},'training_sources':sources,
           'runtime_configs':{g:str(runtime) for g in GROUPS},'g_fill_stats':{'sha256':'1'*64}}
        p={'native_group':'G','group':'G','training_variant':'rect_erase','train_seed':20261113,
           'scope':'s1-interface','protocol_sha256':'2'*64,'runtime_protocol_sha256':sha(runtime),
           'train_manifest_sha256':'a'*64,'expected_eval_manifest_sha256':'f'*64,
           'model_source_sha256':'e'*64,'engine_source_sha256':'c'*64,'training_cloud_source_sha256':'d'*64,
           'source_sha256':{name:sources[name] for name in TRAINING_FILES},'initial_trunk_sha256':'3'*64,
           'g_version':'g-rect-erase-v1.0','g_fill_stats_sha256':'1'*64}
        torch.manual_seed(20261113);net=ForestUNet()
        saved={'format_version':2,'model_version':'unet_v0.1','model_config':net.config(),'state_dict':net.state_dict(),
               'provenance':p,'epoch':1,'group':'G','seed':20261113}
        test('G_provenance_accepted',lambda:validate_provenance(saved,c,'2'*64))
        for name,field,value in [('unknown_group','group','UNKNOWN'),('variant_mismatch','training_variant','multiplicative'),
                ('wrong_native_group','native_group','B_mul'),('wrong_seed','train_seed',99),
                ('wrong_protocol','protocol_sha256','0'*64),('wrong_data','train_manifest_sha256','0'*64),
                ('wrong_G_stats','g_fill_stats_sha256','0'*64)]:
            bad=copy.deepcopy(saved);bad['provenance'][field]=value
            test(name,lambda bad=bad:must_fail(lambda:validate_provenance(bad,c,'2'*64)))
        bad=copy.deepcopy(saved);bad['model_config']['use_edge']=True
        test('G_edge_rejected',lambda:must_fail(lambda:validate_provenance(bad,c,'2'*64)))
        bad=copy.deepcopy(saved);bad['provenance']['source_sha256'].pop('train.py')
        test('incomplete_source_provenance_rejected',lambda:must_fail(lambda:validate_provenance(bad,c,'2'*64)))
        mul=copy.deepcopy(saved);mul.update(group='B_mul');mul['provenance'].update(group='B_mul',native_group='B_mul',training_variant='multiplicative')
        test('B_mul_provenance_accepted',lambda:validate_provenance(mul,c,'2'*64))
        test('duplicate_group_seed_rejected',lambda:must_fail(lambda:reject_duplicate_keys([('G',20261113),('G',20261113)])))
        test('wrong_file_hash_rejected',lambda:must_fail(lambda:checked_file(runtime,'0'*64)))
        checkpoint=root/'fixture.pt';torch.save(saved,checkpoint)
        test('strict_G_checkpoint_load',lambda:load_model(checkpoint,c,'2'*64,'cpu'))
        bad=copy.deepcopy(saved);bad['state_dict'].pop(next(iter(bad['state_dict'])));torch.save(bad,root/'bad.pt')
        test('missing_state_key_rejected',lambda:must_fail(lambda:load_model(root/'bad.pt',c,'2'*64,'cpu'),(RuntimeError,ValueError)))
        bad=copy.deepcopy(saved);key=next(k for k,v in bad['state_dict'].items() if v.is_floating_point());bad['state_dict'][key].view(-1)[0]=float('nan');torch.save(bad,root/'nan.pt')
        test('nonfinite_state_rejected',lambda:must_fail(lambda:load_model(root/'nan.pt',c,'2'*64,'cpu')))
        rows=[]
        for s in ['S0','S1','S2','S3']:
            rows.append({'sample_id':1,'split':'validation','scene':s,'stage':'s1_test','seasons':'' if s=='S0' else '0' if s=='S1' else '0;2',
                'level':'medium','variant':'additive','cloud_strength':'0.5','haze_strength':'0.04',
                'pair_id':'s1_test:validation:1' if s in ['S2','S3'] else '',
                'seed':'123','coverage_target':'[0.4,0.4]','base_geometry_sha256':'4'*64})
        csv=root/'scenes.csv';write_csv(csv,rows)
        test('paired_scene_headers_accepted',lambda:load_scene_rows(csv,{1},'s1_test'))
        changed=copy.deepcopy(rows);changed[-1]['cloud_strength']='0.75';write_csv(root/'unpaired.csv',changed)
        test('unpaired_intensity_rejected',lambda:must_fail(lambda:load_scene_rows(root/'unpaired.csv',{1},'s1_test')))
        changed=copy.deepcopy(rows);changed[-1]['split']='test';write_csv(root/'test.csv',changed)
        test('official_test_rejected',lambda:must_fail(lambda:load_scene_rows(root/'test.csv',{1},'s1_test')))
        write_csv(root/'duplicates.csv',rows+rows[:1])
        test('duplicate_scene_rejected',lambda:must_fail(lambda:load_scene_rows(root/'duplicates.csv',{1},'s1_test')))
    result={'status':'PASS','tests':RESULTS,'total':len(RESULTS),'source_sha256':sha(__file__),
            'fixture_only':True,'real_checkpoint_training':False,'official_test_accessed':False}
    save_json(Path(__file__).resolve().parent.parent/'task02_tests'/'test_result.json',result)
    print(json.dumps({'status':'PASS','tests':len(RESULTS),'cases':[r['case'] for r in RESULTS]}))

if __name__=='__main__':main()
