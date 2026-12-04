"""Collect images with Playwright and annotate them with Grounding DINO.

Example: python collect_and_annotate.py --query "industrial robotic arm" --limit 150
"""
import argparse, json, time, hashlib
from pathlib import Path
from urllib.parse import urlparse
import requests
from PIL import Image
from io import BytesIO

OUT = Path('data')

def collect(query: str, limit: int, output: Path):
    from playwright.sync_api import sync_playwright
    output.mkdir(parents=True, exist_ok=True)
    urls = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.goto('https://www.bing.com/images/search?q=' + requests.utils.quote(query), wait_until='domcontentloaded', timeout=60000)
        for _ in range(12):
            page.mouse.wheel(0, 1800); page.wait_for_timeout(700)
            for node in page.locator('a.iusc').all():
                try:
                    meta = json.loads(node.get_attribute('m') or '{}')
                    url = meta.get('murl')
                    if url and url.startswith('http') and url not in urls: urls.append(url)
                except Exception: pass
            if len(urls) >= limit * 2: break
        browser.close()
    saved, seen = [], set()
    for url in urls:
        if len(saved) >= limit: break
        try:
            r = requests.get(url, timeout=15, headers={'User-Agent':'Mozilla/5.0'})
            r.raise_for_status(); im = Image.open(BytesIO(r.content)).convert('RGB')
            if im.width < 400 or im.height < 300: continue
            digest = hashlib.sha256(r.content).hexdigest()
            if digest in seen: continue
            seen.add(digest); path = output / f'{digest[:16]}.jpg'; im.save(path, quality=92)
            saved.append({'file_name':path.name,'source_url':url,'width':im.width,'height':im.height})
        except Exception: continue
    print(f'Downloaded {len(saved)} images to {output} (requested {limit}).')
    return saved

def annotate(images, image_dir: Path, query: str, threshold: float, destination: Path):
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    model_id = 'IDEA-Research/grounding-dino-tiny'
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'; model.to(device).eval()
    coco = {'info':{'description':'Grounding DINO auto-annotations; review before use'},'licenses':[],
            'categories':[{'id':1,'name':query.lower(),'supercategory':'object'}], 'images':[], 'annotations':[]}
    ann_id = 1
    for image_id, item in enumerate(images, 1):
        path = image_dir / item['file_name']; im = Image.open(path).convert('RGB')
        inputs = processor(images=im, text=query.lower().rstrip('.')+'.', return_tensors='pt').to(device)
        with torch.no_grad(): outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(outputs, inputs.input_ids,
            threshold=threshold, text_threshold=threshold, target_sizes=[(im.height,im.width)])[0]
        coco['images'].append({'id':image_id,'file_name':item['file_name'],'width':im.width,'height':im.height})
        for box, score in zip(result['boxes'].cpu().tolist(), result['scores'].cpu().tolist()):
            x1,y1,x2,y2 = box; w=max(0,x2-x1); h=max(0,y2-y1)
            if w <= 1 or h <= 1: continue
            coco['annotations'].append({'id':ann_id,'image_id':image_id,'category_id':1,
                'bbox':[round(x1,2),round(y1,2),round(w,2),round(h,2)],'area':round(w*h,2),
                'iscrowd':0,'score':round(float(score),5)}); ann_id += 1
    destination.parent.mkdir(parents=True,exist_ok=True); destination.write_text(json.dumps(coco,indent=2))
    print(f'Wrote {len(coco["images"])} images and {len(coco["annotations"])} boxes to {destination}')

if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--query',default='industrial robotic arm'); ap.add_argument('--limit',type=int,default=150)
    ap.add_argument('--threshold',type=float,default=.30); ap.add_argument('--images',type=Path,default=OUT/'images'); ap.add_argument('--coco',type=Path,default=OUT/'annotations.json')
    a=ap.parse_args(); records=collect(a.query,a.limit,a.images); annotate(records,a.images,a.query,a.threshold,a.coco)
