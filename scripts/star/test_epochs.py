"""Use CRA.eval on the actual test split. Export no accuracy for hidden labels."""
import csv,os,json,hashlib,time,types,sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import torch,yaml
from utils import build_tokenizer,Metric
from utils.misc import setup_seed
from utils.dataloader.dataloaders import VideoQADataset,videoqa_collate_fn
from pipeline.cra_pipeline import CRAPipeline
from models import model_fns
from export_csv import export
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def wait(path):
    while not path.exists():time.sleep(12)
    return json.loads(path.read_bytes())
out=Path('metrics')
cfg=yaml.safe_load(Path('star.yml').read_text())
def run():
    inputs=wait(out/'test_inputs.json')
    for f,h in inputs['sha256'].items():assert digest(Path('data')/f)==h
    setup_seed(cfg['misc']['seed'])
    tokenizer=build_tokenizer(cfg)
    data=VideoQADataset(cfg,"test",tokenizer,None)
    assert len(data)==7377 and data.split=="test" and (data.data.answer=="").all()
    for rec in data.gsub.values():
        rec['location']={k:[[0.,0.]] for k in rec['location']}
    loader=torch.utils.data.DataLoader(data,batch_size=cfg["dataset"]["batch_size"],num_workers=4,
        shuffle=False,collate_fn=videoqa_collate_fn,persistent_workers=True)
    pipeline=types.SimpleNamespace(cfgs=cfg,metric=Metric(cfg),model=model_fns[cfg['model']['name']](cfg,tokenizer).cuda())
    for epoch in range(1,31):
        path=out/f'test_{epoch:02}.json'
        val=wait(out/f'val_{epoch:02}.json')
        if path.exists():
            assert json.loads(path.read_bytes())['sha256']==val['sha256']
            continue
        print("START TEST",epoch,flush=True)
        ck=Path(f'ram/ckpt/epoch_{epoch:02}.pth')
        assert digest(ck)==val['sha256']
        state=torch.load(ck,weights_only=True,map_location='cpu')
        assert state["epoch"]==epoch and state["config_sha256"]==digest(Path("star.yml"))
        pipeline.model.load_state_dict(state["state_dict"],strict=True)
        del state
        scores,output=CRAPipeline.eval(pipeline,loader)
        predictions=output["result"]
        assert len(predictions)==7377 and all(x["answer"]==-1 and 0<=x["prediction"]<4 for x in predictions.values())
        assert all(set(output[name])==set(predictions) for name in ('tg','ph','merge'))
        answer_list=[]
        spans={}
        for k,v in predictions.items():
            vid,qid=k.split('_',1)
            answer_list.append({"question_id":qid,"choice_id":int(v["prediction"])})
            spans[qid]={"video_id":vid,"pre_hoc_relative":output["tg"][k],"post_hoc_seconds":output["ph"][k],"merge_seconds":output["merge"][k]}
        assert len(spans)==7377
        preds=out/f"predictions_{epoch:02}.zip"
        with ZipFile(preds,'w',compression=ZIP_DEFLATED) as z:
            z.writestr("choices.json",json.dumps(answer_list))
            z.writestr("spans.json",json.dumps(spans,default=float,allow_nan=False))
        records={}
        for key in ["pre-hoc","post-hoc","merge"]:
            row=scores[key]
            assert len(row)==8
            records[key]={k:(None if k in ("Acc&GQA","Acc&VQA") else float(v)) for k,v in row.items()}
        info={"epoch":epoch,"sha256":val["sha256"],"prediction_sha256":digest(preds),"count":7377,
              "test":records,"labels":"hidden","grounding":"public STAR start/end, all test rows"}
        path.with_suffix(".tmp").write_text(json.dumps(info,allow_nan=False,indent=2))
        path.with_suffix(".tmp").replace(path)
        export()
        print("TEST_DONE",epoch,info["test"]["merge"],flush=True)
if __name__=="__main__":run()
