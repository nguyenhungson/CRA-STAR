"""Use the original notebook's patched repo. Observe logging and preserve epoch states."""
import os, time, hashlib, json, sys, functools, numbers, argparse, math, csv
from pathlib import Path
import torch, yaml, wandb
from pipeline.cra_pipeline import CRAPipeline
from pipeline.base import BasePipeline
from main import main
from wandb.sdk.wandb_run import Run
from hashlib import sha256

def digest(file):
    with file.open("rb") as h: return hashlib.file_digest(h,'sha256').hexdigest()

def check():
    assert Path('commit.txt').read_text().strip()=='aaf4da4961337b3f2db53b2493ce0faa5ac05012'
    sources=json.loads(Path("hashes.json").read_text())
    for name,expected in sources.items():
        if not name.startswith('test_source/'):assert digest(Path("data")/name)==expected,name
    cfg=yaml.safe_load(Path("star.yml").read_text())
    assert [cfg["optim"]["epochs"],cfg["optim"]["lr"],cfg["dataset"]["batch_size"],cfg["misc"]["seed"]]==[30,1e-5,64,2024]
    assert cfg["stat"]["resume"] is None
    assert cfg["wandb"]["mode"]=="offline"
    assert not list(Path("ram/ckpt").glob("epoch*.pth")), "prior checkpoints present"
    print("Input SHA-256 verified, training only on STAR train",torch.cuda.get_device_name(0))

out=Path("metrics")
out.mkdir(exist_ok=True)
log_original=Run.log
wb_rows={}
def capture(self, data, *args, **kwargs):
    if 'epoch' in data and 'optim/lr' in data:
        clean={k:v for k,v in data.items() if not k.startswith(('test/','test_'))}
        wb_rows[int(data['epoch'])]=clean
        return log_original(self, clean, *args, **kwargs)
    return log_original(self,data,*args,**kwargs)

train=CRAPipeline._train_epoch
def train_epoch(self, epoch):
    t=time.monotonic()
    if epoch==1:
        print("Train batches",len(self.train_dataloader),"Val",len(self.val_dataloader),"parameters",sum(p.numel() for p in self.model.parameters()))
        if os.environ.get("CRA_RECOMPUTE")=="1":
            from transformers import RobertaModel
            mods=[m for m in self.model.modules() if isinstance(m,RobertaModel)]
            assert mods
            for sub in mods:sub.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            print("Recompute RoBERTa activations",len(mods))
    score,result=train(self,epoch)
    assert score is not None and set(score)>=set(["val_acc","val_pre-hoc","val_post-hoc","val_merge"])
    self.star_stats={"epoch":int(epoch),"validation":{k[4:]:v for k,v in score.items() if k.startswith("val_")},
        "train":{k:float(v) for k,v in self.monitor.name2val.items() if isinstance(v,numbers.Number)},
        "optim/lr":float(self.optimizer.param_groups[0]["lr"]),"seconds":time.monotonic()-t,
        "count":len(self.val_dataloader.dataset),"peak_bytes":int(torch.cuda.max_memory_allocated())}
    assert self.star_stats['count']==7098
    return score,result

native_save=BasePipeline._save_checkpoint
def snapshot(self,epoch,save_best=False):
    native_save(self,epoch,save_best)
    dest=Path(f"ram/ckpt/epoch_{epoch:02}.pth")
    assert not dest.exists()
    tmp=dest.with_suffix('.partial')
    meta={"epoch":int(epoch),"monitor_best":float(self.mnt_best),
          "commit":Path("commit.txt").read_text().strip(),"dataset":"STAR",
          "config_sha256":digest(Path("star.yml"))}
    torch.save({**meta,"state_dict":self.model.state_dict()},tmp)
    state=torch.load(tmp,map_location='meta',weights_only=True)
    assert state['epoch']==epoch and list(self.model.state_dict())==list(state['state_dict'])
    assert all(t.dtype==state['state_dict'][k].dtype and t.shape==state['state_dict'][k].shape for k,t in self.model.state_dict().items())
    tmp.replace(dest)
    row={**self.star_stats,**meta,"is_best_val":bool(save_best),"bytes":dest.stat().st_size,"sha256":digest(dest),
         "wandb":wb_rows.pop(epoch,{})}
    path=out/f"val_{epoch:02}.json"
    path.with_suffix(".tmp").write_text(json.dumps(row,default=float,allow_nan=False,indent=2))
    path.with_suffix(".tmp").replace(path)
    print("STAR_SAVED",dest,row["sha256"],row["validation"]["acc"],row['seconds'],flush=True)
if __name__=="__main__":
    check()
    Run.log=capture
    BasePipeline._save_checkpoint=snapshot
    CRAPipeline._train_epoch=train_epoch
    main(argparse.Namespace(cfg="star.yml",cuda="0",R="",infer=False))
    assert len(list(out.glob("val_??.json")))==30
    print("STAR_TRAIN_DONE")
