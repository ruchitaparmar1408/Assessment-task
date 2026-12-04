"""COCO reader and geometry-safe OpenCV preprocessing for image-level labels."""
import json, random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class CocoImageDataset(Dataset):
    def __init__(self, annotation_file, image_root, image_size=256, augment=False):
        self.root=Path(image_root); self.size=image_size; self.augment=augment
        coco=json.loads(Path(annotation_file).read_text())
        self.images={x['id']:x for x in coco['images']}; self.categories=sorted(coco['categories'],key=lambda x:x['id'])
        self.cat_to_idx={c['id']:i for i,c in enumerate(self.categories)}
        self.anns={i:[] for i in self.images}
        for a in coco['annotations']: self.anns.setdefault(a['image_id'],[]).append(a)
        self.ids=list(self.images)
    def __len__(self): return len(self.ids)
    def __getitem__(self,index):
        image_id=self.ids[index]; meta=self.images[image_id]
        img=cv2.imread(str(self.root/meta['file_name']))
        if img is None: raise FileNotFoundError(self.root/meta['file_name'])
        img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB); h,w=img.shape[:2]
        boxes=np.array([a['bbox'] for a in self.anns.get(image_id,[])],dtype=np.float32).reshape(-1,4)
        labels=np.zeros(len(self.categories),dtype=np.float32)
        for a in self.anns.get(image_id,[]): labels[self.cat_to_idx[a['category_id']]]=1.
        # Letterbox resize: preserve geometry and transform xywh boxes with same scale/offset.
        scale=min(self.size/w,self.size/h); nw,nh=round(w*scale),round(h*scale)
        img=cv2.resize(img,(nw,nh),interpolation=cv2.INTER_AREA)
        canvas=np.zeros((self.size,self.size,3),dtype=np.uint8); ox=(self.size-nw)//2; oy=(self.size-nh)//2
        canvas[oy:oy+nh,ox:ox+nw]=img
        if len(boxes): boxes[:,0]=boxes[:,0]*scale+ox; boxes[:,1]=boxes[:,1]*scale+oy; boxes[:,2:]*=scale
        if self.augment:
            # Horizontal flip: x' = W - (x+w); boxes remain valid.
            if random.random()<.5:
                canvas=cv2.flip(canvas,1)
                if len(boxes): boxes[:,0]=self.size-(boxes[:,0]+boxes[:,2])
            angle=random.uniform(-8,8); tx=random.uniform(-.04,.04)*self.size; ty=random.uniform(-.04,.04)*self.size
            mat=cv2.getRotationMatrix2D((self.size/2,self.size/2),angle,1.0); mat[:,2]+=[tx,ty]
            canvas=cv2.warpAffine(canvas,mat,(self.size,self.size),borderMode=cv2.BORDER_CONSTANT)
            if len(boxes):
                corners=np.stack([boxes[:,[0,1]],boxes[:,[0,1]]+boxes[:,[2,3]],boxes[:,[0,1]]+np.stack([boxes[:,2],np.zeros(len(boxes))],1),boxes[:,[0,1]]+np.stack([np.zeros(len(boxes)),boxes[:,3]],1)],axis=1)
                pts=np.concatenate([corners,np.ones((*corners.shape[:2],1))],axis=2)@mat.T
                lo=pts.min(1); hi=pts.max(1); boxes=np.concatenate([lo,np.maximum(0,hi-lo)],1)
                boxes[:,[0,2]]=boxes[:,[0,2]].clip(0,self.size); boxes[:,[1,3]]=boxes[:,[1,3]].clip(0,self.size)
        # ImageNet-style normalization, RGB -> CHW.
        arr=canvas.astype(np.float32)/255.; arr=(arr-np.array([.485,.456,.406]))/np.array([.229,.224,.225])
        return torch.from_numpy(arr.transpose(2,0,1).copy()),torch.from_numpy(labels),{'image_id':image_id,'boxes':torch.from_numpy(boxes.copy())}
