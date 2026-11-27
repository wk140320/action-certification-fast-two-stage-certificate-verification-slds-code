#!/usr/bin/env python3
import csv,io,json,math,sys,time,pathlib,zipfile,hashlib,statistics,os
from datetime import datetime
P=pathlib.Path(__file__).resolve().parent; ROOT=P.parents[1]; R256=ROOT/'Gemini_Revision_R256_Shift_Value/Gemini_Results'; R255=ROOT/'Gemini_Revision_R255_CertUtility_Recovery/Gemini_Results'; PUB=ROOT/'Gemini_Revision_R254_RealTransfer/Gemini_Results/new_public_data'
sys.path[:0]=[str(R256/'src'),str(R256/'scripts')]
from explore_r256_drift_and_voi import fit_logreg,slds_p1_point
import r252_verifier_api as api
import r253_certifier as c253

def prefix_lines(path):
 f=open(path,'rb',buffering=0); h=hashlib.sha256(); total=0
 try:
  while True:
   b=bytearray()
   while True:
    v=f.read(1)
    if not v: break
    b.extend(v); h.update(v); total+=1
    if v==b'\n':break
   if not b:break
   yield bytes(b).decode(),h,total
 finally:f.close()
def dict_stream(path):
 it=prefix_lines(path); header,_,_=next(it); keys=next(csv.reader([header])); prev=''
 for line,h,n in it:
  v=next(csv.reader([line])); d=dict(zip(keys,v)); assert d['Date']>prev,(d['Date'],prev);prev=d['Date'];yield d,h,n

def load_A():
 fs=dict_stream(PUB/'austria_A_df_features.csv'); os_=dict_stream(PUB/'austria_A_df_occ.csv'); fr,fh,fb=next(fs); o,oh,ob=next(os_); wins=[]; group=[]; matches=0
 while True:
  if fr['Date']<o['Date']:fr,fh,fb=next(fs);continue
  if o['Date']<fr['Date']:o,oh,ob=next(os_);continue
  r=dict(fr);r['occ']=int(float(o['Image-based-occupancy'])>0);r['ts']=datetime.fromisoformat(r['Date']).timestamp();group.append(r);matches+=1
  if len(group)==10:
   if group[-1]['ts']-group[0]['ts']==2700:wins.append(group)
   group=[]
   if len(wins)==1853:break
  fr,fh,fb=next(fs);o,oh,ob=next(os_)
 meta={'last_date':wins[-1][-1]['Date'],'feature_prefix_bytes':fb,'feature_prefix_sha256':fh.hexdigest(),'occ_prefix_bytes':ob,'occ_prefix_sha256':oh.hexdigest(),'matched_rows':matches,'n_windows':len(wins),'method':'unbuffered one byte; stopped before reading following record'}
 fs.close();os_.close();return wins[:1390],wins[1390:],meta

def load_B():
 with zipfile.ZipFile(PUB/'austria_11573783.zip') as z:
  ff={r['Date']:r for r in csv.DictReader(io.StringIO(z.read('data/intermi/Room_B/df_features.csv').decode()))};oo={r['Date']:r for r in csv.DictReader(io.StringIO(z.read('data/intermi/Room_B/df_occ.csv').decode()))}
 rows=[]
 for dt in sorted(ff):
  if dt in oo:
   r=dict(ff[dt]);r['occ']=int(float(oo[dt]['Image-based-occupancy'])>0);r['ts']=datetime.fromisoformat(dt).timestamp();rows.append(r)
 return [rows[i:i+10] for i in range(0,len(rows)-9,10) if rows[i+9]['ts']-rows[i]['ts']==2700]

def offsets(wins,base):
 hist=[];streak=0;out=[]
 for w in wins:
  buf=sorted(hist[-480:]); d=(buf[int(.15*(len(buf)-1))]-base) if len(buf)>=120 else 0.;streak=streak+1 if abs(d)>=20 else 0
  out.append({'raw':0.,'full':d,'half':.5*d,'gate':d if streak>=6 else 0.})
  hist.extend(float(r['co2']) for r in w)
 return out

def features(w,off,secondary):
 vals=[float(w[-1]['co2'])-off,float(w[-1]['co2'])-float(w[0]['co2'])]
 return vals+[float(w[-1]['motion']),float(w[-1]['light'])] if secondary else vals

def stat(rows):
 fp=sum(x['fp'] for x in rows);fn=sum(x['fn'] for x in rows); rev=sum(x['review'] for x in rows)
 return {'n':len(rows),'fp':fp,'fn':fn,'reviews':rev,'loss':fp+5*fn+.25*rev}

def main():
 start=time.perf_counter();tr,dev,meta=load_A(); B=load_B(); assert len(tr)==1390 and len(dev)==463 and len(B)==635
 old_log=[json.loads(x) for x in (R256/'results/R256_Austria_PerWindow.jsonl').open() if x.strip()]; Aref=[x for x in old_log if x['room']=='AustriaA_Dev463'];Bref=[x for x in old_log if x['room']=='AustriaB_Dev635'];assert all(w[-1]['Date']==r['date'] for w,r in zip(dev,Aref)) and all(w[-1]['Date']==r['date'] for w,r in zip(B,Bref))
 (P/'forward_input_boundary.json').write_text(json.dumps(meta,indent=2));print('INPUT',meta,flush=True)
 cfg=json.loads((R255/'configs/r255_austria_A_phys_v3.json').read_text());m=cfg['model'];mu=cfg['mu_c'];sd=cfg['sd_c'];base=sorted(float(x['co2']) for w in tr for x in w)[int(.15*(len(tr)*10-1))]
 y=[w[-1]['occ'] for w in tr];sec,_=fit_logreg([features(w,0,True) for w in tr],y); lr,_=fit_logreg([features(w,0,False) for w in tr],y)
 leg=json.loads((PUB/'austria_A_slds_fulltrain_model.json').read_text());lm=api.Model1D(**leg['model']);risk=api.RiskSpec(K=2,num_actions=2,loss=[[0.,5.],[1.,0.]]);lmu=leg['fit_config']['mu_rh1_train'];lsd=leg['fit_config']['sd_rh1_train']
 out=[]
 for name,wins in [('A',dev),('B',B)]:
  off=offsets(wins,base)
  for i,(w,ofs) in enumerate(zip(wins,off)):
   rec={'room':name,'index':i,'date':w[-1]['Date'],'truth':w[-1]['occ'],'offsets':ofs,'p':{},'p_sec':{},'p_lr':{}}
   for k,d in ofs.items():
    rec['p'][k]=slds_p1_point([(float(r['co2'])-d-mu)/sd for r in w],m,1.,28);rec['p_sec'][k]=sec([features(w,d,True)])[0];rec['p_lr'][k]=lr([features(w,d,False)])[0]
   rec['legacy']=c253.point_nominal_predict(lm,risk,[(float(r['co2'])-lmu)/lsd for r in w])['decision'];out.append(rec)
   if i%100==0:print(name,i,'elapsed',round(time.perf_counter()-start,1),flush=True)
 (P/'forward_predictions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in out))
 # Parameter grid specified by this script; only first 231 A windows enter selection.
 thresholds=[1/6,.22,.30,.40,.50]; bands=[(0.,0.),(.08,.38),(.12,.25),(.15,.35),(.2,.4)]; methods=['raw','full','half','gate']; candidates=[]
 def actions(r,k,t,band):
  p=r['p'][k];a=int(p>=t); rev=int(band[0]<=p<band[1]);final=int(r['p_sec'][k]>=1/6) if rev else a;z=r['truth'];fp=int(final==1 and z==0);fn=int(final==0 and z==1)
  return {'primary':a,'review':rev,'final':final,'fp':fp,'fn':fn,'loss':fp+5*fn+.25*rev}
 A=[x for x in out if x['room']=='A'];train=A[:231]
 for k in methods:
  for t in thresholds:
   for band in bands:
    st=stat([actions(x,k,t,band) for x in train]);candidates.append({'method':k,'threshold':t,'band':band,**st})
 winner=min(enumerate(candidates),key=lambda x:(x[1]['loss'],x[1]['reviews'],x[0]))[1]
 # Main comparator set has shared secondary and review opportunity when applicable.
 policies={'selected':(winner['method'],winner['threshold'],winner['band']),'never':('raw',1/6,(.08,.38)),'always':('full',1/6,(.08,.38)),'half':('half',1/6,(.08,.38)),'gate':('gate',1/6,(.08,.38))}
 scores={};details=[]
 for partition,rs in [('A_select',A[:231]),('A_forward',A[231:]),('B_dev',[x for x in out if x['room']=='B'])]:
  scores[partition]={}
  for label,(k,t,band) in policies.items():
   vals=[]
   for x in rs:
    result=actions(x,k,t,band);vals.append(result);details.append({'partition':partition,'room':x['room'],'index':x['index'],'date':x['date'],'truth':x['truth'],'policy':label,'offset':x['offsets'][k],'p':x['p'][k],'p_sec_if_review':x['p_sec'][k] if result['review'] else None,**result})
   scores[partition][label]=stat(vals)
  for label in ('legacy','logreg_full'):
   vals=[]
   for x in rs:
    p=x['p_lr']['full']; review=int(.08<=p<.38) if label=='logreg_full' else 0;primary=int(p>=1/6) if label=='logreg_full' else x['legacy'];final=int(x['p_sec']['full']>=1/6) if review else primary; z=x['truth'];fp=int(final==1 and z==0);fn=int(final==0 and z==1);res={'primary':primary,'review':review,'final':final,'fp':fp,'fn':fn,'loss':fp+5*fn+.25*review};vals.append(res);details.append({'partition':partition,'room':x['room'],'index':x['index'],'date':x['date'],'truth':z,'policy':label,'offset':x['offsets']['full'] if label=='logreg_full' else 0,'p':p if label=='logreg_full' else None,'p_sec_if_review':x['p_sec']['full'] if review else None,**res})
   scores[partition][label]=stat(vals)
 result={'protocol':'R257_前向开发方案_v1.md','A_selection_n':231,'grid':{'methods':methods,'thresholds':thresholds,'bands':bands},'winner':winner,'scores':scores,'train_candidates':candidates,'elapsed_s':time.perf_counter()-start,'input_boundary':meta}
 (P/'forward_development_summary.json').write_text(json.dumps(result,indent=2));
 with (P/'forward_development_per_window.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)
 print(json.dumps({'winner':winner,'scores':scores},indent=2),flush=True)
if __name__=='__main__':main()
