"""RAG auditor with deterministic Python tools; supports OpenAI-compatible API."""
import argparse, json, os, re
from pathlib import Path
import numpy as np

def dataset_stats(coco_path, min_area=256, imbalance_ratio=5.0):
    coco=json.loads(Path(coco_path).read_text()); cats={c['id']:c['name'] for c in coco.get('categories',[])}
    counts={name:0 for name in cats.values()}; areas=[]; small=[]
    for ann in coco.get('annotations',[]):
        name=cats.get(ann['category_id'],'unknown'); counts[name]=counts.get(name,0)+1
        area=float(ann.get('area',ann['bbox'][2]*ann['bbox'][3])); areas.append(area)
        if area<min_area: small.append({'annotation_id':ann.get('id'),'image_id':ann.get('image_id'),'area':area})
    vals=list(counts.values()); ratio=max(vals)/max(1,min(vals)) if vals else 0
    return {'images':len(coco.get('images',[])),'annotations':len(coco.get('annotations',[])),'class_counts':counts,
            'class_imbalance_ratio':ratio,'small_boxes_threshold_px2':min_area,'small_boxes':small[:100],
            'area_min':min(areas) if areas else None,'area_median':float(np.median(areas)) if areas else None,'area_max':max(areas) if areas else None,
            'imbalance_flag':ratio>=imbalance_ratio}

def metric_summary(metrics_path):
    data=json.loads(Path(metrics_path).read_text()); return {'epochs':len(data),'best_val_loss':min((r['val_loss'] for r in data),default=None),'last_epoch':data[-1] if data else None}

def chunks(coco_path, metrics_path, chunk_size=25):
    coco=json.loads(Path(coco_path).read_text()); anns=coco.get('annotations',[]); result=[]
    for i in range(0,len(anns),chunk_size): result.append('COCO annotation records: '+json.dumps(anns[i:i+chunk_size]))
    result.append('COCO categories/images summary: '+json.dumps({'categories':coco.get('categories',[]),'images':len(coco.get('images',[]))}))
    if metrics_path and Path(metrics_path).exists(): result.append('Training metrics: '+Path(metrics_path).read_text())
    return result

def answer(query, coco_path, metrics_path=None):
    # Explicitly route common statistical questions to auditable Python functions.
    q=query.lower(); tool_results=[]
    if any(k in q for k in ['small box','small bounding','tiny box','area']): tool_results.append({'tool':'dataset_stats','result':dataset_stats(coco_path)})
    if any(k in q for k in ['imbalance','class balance','class count','distribution']): tool_results.append({'tool':'dataset_stats','result':dataset_stats(coco_path)})
    if any(k in q for k in ['training','loss','epoch','metric','converge']):
        if metrics_path and Path(metrics_path).exists(): tool_results.append({'tool':'metric_summary','result':metric_summary(metrics_path)})
        else: tool_results.append({'tool':'metric_summary','result':'Metrics file not found; run train.py first.'})
    retrieved=chunks(coco_path,metrics_path)
    # Optional hosted LLM synthesis; no API key is required for transparent deterministic report.
    if os.getenv('OPENAI_API_KEY'):
        try:
            from openai import OpenAI
            client=OpenAI(); context='\n'.join(retrieved[:8])+'\nTOOL RESULTS: '+json.dumps(tool_results)
            response=client.chat.completions.create(model=os.getenv('OPENAI_MODEL','gpt-4o-mini'),messages=[{'role':'system','content':'Audit the dataset using only supplied evidence. Cite the relevant annotation/metric evidence. If missing, say so.'},{'role':'user','content':f'Question: {query}\nEvidence:\n{context}'}],temperature=0)
            return response.choices[0].message.content,tool_results
        except Exception as e: print('LLM unavailable; using deterministic summary:',e)
    if not tool_results: tool_results=[{'tool':'dataset_stats','result':dataset_stats(coco_path)}]
    return 'Evidence-grounded audit results:\n'+json.dumps(tool_results,indent=2),tool_results

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--coco',default='data/annotations.json'); p.add_argument('--metrics',default='artifacts/metrics.json'); p.add_argument('--query',default='Are there suspiciously small boxes or class imbalance?'); a=p.parse_args()
    text,tools=answer(a.query,a.coco,a.metrics); print(text); print('\nTool calls demonstrated:',len(tools))
