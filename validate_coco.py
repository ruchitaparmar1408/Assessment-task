"""Minimal COCO schema and geometry validation for this assignment."""
import argparse,json
from pathlib import Path

def validate(path):
    d=json.loads(Path(path).read_text()); errors=[]
    for key in ('images','annotations','categories'):
        if not isinstance(d.get(key),list): errors.append(f'{key} must be a list')
    image_ids={x.get('id') for x in d.get('images',[])}; cat_ids={x.get('id') for x in d.get('categories',[])}
    for i,im in enumerate(d.get('images',[])):
        for k in ('id','file_name','width','height'):
            if k not in im: errors.append(f'images[{i}] missing {k}')
    for i,a in enumerate(d.get('annotations',[])):
        for k in ('id','image_id','category_id','bbox','area','iscrowd'):
            if k not in a: errors.append(f'annotations[{i}] missing {k}')
        if a.get('image_id') not in image_ids: errors.append(f'annotations[{i}] unknown image_id')
        if a.get('category_id') not in cat_ids: errors.append(f'annotations[{i}] unknown category_id')
        b=a.get('bbox',[])
        if len(b)!=4 or any(not isinstance(v,(int,float)) for v in b) or b[2]<=0 or b[3]<=0: errors.append(f'annotations[{i}] invalid bbox')
    print(f"Images={len(d.get('images',[]))}, annotations={len(d.get('annotations',[]))}, categories={len(d.get('categories',[]))}")
    if errors: print('\n'.join(errors[:30])); raise SystemExit(1)
    print('COCO structural validation passed. Review auto-label quality manually before training.')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('coco',nargs='?',default='data/annotations.json'); validate(p.parse_args().coco)
