"""Train a compact custom CNN for COCO-derived image-level category presence."""
import argparse, json, random
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from dataset import CocoImageDataset

class ConvBlock(nn.Module):
    def __init__(self,cin,cout,stride=1):
        super().__init__(); self.main=nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True),nn.Conv2d(cout,cout,3,1,1,bias=False),nn.BatchNorm2d(cout))
        self.skip=nn.Identity() if cin==cout and stride==1 else nn.Sequential(nn.Conv2d(cin,cout,1,stride,bias=False),nn.BatchNorm2d(cout))
        self.act=nn.ReLU(inplace=True)
    def forward(self,x): return self.act(self.main(x)+self.skip(x))
class SmallCNN(nn.Module):
    def __init__(self,n_classes):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,32,3,2,1),nn.BatchNorm2d(32),nn.ReLU(),ConvBlock(32,64,2),ConvBlock(64,128,2),ConvBlock(128,192,2),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.25),nn.Linear(192,n_classes))
    def forward(self,x): return self.net(x)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--coco',default='data/annotations.json'); p.add_argument('--images',default='data/images'); p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--lr',type=float,default=1e-3); p.add_argument('--seed',type=int,default=42); p.add_argument('--patience',type=int,default=5); p.add_argument('--logdir',default='runs/experiment'); a=p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds=CocoImageDataset(a.coco,a.images,augment=True); nval=max(1,int(.2*len(ds))); ntrain=len(ds)-nval
    train_ds,val_ds=random_split(ds,[ntrain,nval],generator=torch.Generator().manual_seed(a.seed))
    train_dl=DataLoader(train_ds,batch_size=a.batch_size,shuffle=True,num_workers=0); val_dl=DataLoader(val_ds,batch_size=a.batch_size)
    model=SmallCNN(len(ds.categories)).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=2); criterion=nn.BCEWithLogitsLoss()
    from torch.utils.tensorboard import SummaryWriter
    writer=SummaryWriter(a.logdir); best=float('inf'); stale=0; history=[]
    for epoch in range(1,a.epochs+1):
        model.train(); tl=0.
        for x,y,_ in train_dl:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); logits=model(x); loss=criterion(logits,y); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step(); tl+=loss.item()*len(x)
        model.eval(); vl=0.; correct=total=0
        with torch.no_grad():
            for x,y,_ in val_dl:
                x,y=x.to(device),y.to(device); logits=model(x); vl+=criterion(logits,y).item()*len(x); pred=(logits.sigmoid()>=.5); correct+=(pred==y.bool()).sum().item(); total+=y.numel()
        tl/=max(1,ntrain); vl/=max(1,nval); acc=correct/max(1,total); scheduler.step(vl)
        row={'epoch':epoch,'train_loss':tl,'val_loss':vl,'val_element_accuracy':acc,'lr':opt.param_groups[0]['lr']}; history.append(row)
        for k,v in row.items():
            if k!='epoch': writer.add_scalar(k,v,epoch)
        # Log an augmented training image each epoch.
        sample=train_ds[0][0]; writer.add_image('sample/normalized',sample,epoch, dataformats='CHW')
        print(json.dumps(row))
        if vl<best:
            best=vl; stale=0; Path('artifacts').mkdir(exist_ok=True); torch.save({'model':model.state_dict(),'classes':[c['name'] for c in ds.categories]},'artifacts/best_model.pt')
        else: stale+=1
        if stale>=a.patience: print(f'Early stopping at epoch {epoch}'); break
    Path('artifacts').mkdir(exist_ok=True); Path('artifacts/metrics.json').write_text(json.dumps(history,indent=2)); writer.close()
if __name__=='__main__': main()
