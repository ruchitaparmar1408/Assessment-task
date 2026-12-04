# Augle AI Intern Assignment — Vision Curation, Training & Data Audit

This repository implements the assignment's three phases. The example category is **industrial robotic arms**; change the prompt with `--query` as needed. Auto-generated annotations are noisy and must be reviewed before treating metrics as meaningful.

## Quick start

Python 3.10/3.11 recommended. Create a virtual environment, install dependencies, then install the Playwright browser:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
```

### Phase 1 — collect and annotate

```bash
python collect_and_annotate.py --query "industrial robotic arm" --limit 150
python validate_coco.py data/annotations.json
```

Images are collected from Bing Images via Playwright and downloaded only when the source is accessible. Respect source terms, copyright, robots policies, and use the data only where permitted. The script may collect fewer than 150 images; check its output and repeat/refine the query if necessary. Grounding DINO produces COCO `images`, `annotations`, and `categories`; boxes are `[x,y,width,height]` in original-image pixels. The `score` is retained as an extra annotation field. Validate and manually inspect labels.

### Phase 2 — train

```bash
python train.py --coco data/annotations.json --images data/images --epochs 30
 tensorboard --logdir runs
```

The supplied CNN is custom (residual convolution blocks; no pretrained backbone). Since this compact implementation uses image-level category-presence targets derived from COCO boxes, it trains a multi-label classifier, not a detector. It uses BCE-with-logits, AdamW, ReduceLROnPlateau, gradient clipping, early stopping, seeded split, and TensorBoard scalar/image logging. Best weights and metrics are written under `artifacts/`.

**Geometry note:** `dataset.py` letterboxes images and transforms boxes with the same scale/offset. Augmentation includes horizontal reflection and affine rotation/translation; box corners are transformed and re-enclosed. The CNN currently consumes image-level labels; transformed boxes are returned for inspection/future detector training.

### Phase 3 — audit

```bash
python llm_auditor.py --coco data/annotations.json --metrics artifacts/metrics.json --query "Find suspiciously small boxes"
python llm_auditor.py --coco data/annotations.json --metrics artifacts/metrics.json --query "Is there class imbalance?"
```

These demonstrate two Python-tool scenarios: small-box/area audit and class-count/imbalance audit. A training-metric query invokes the metric summary tool. The auditor chunks the COCO annotations and metrics as retrieval context. Set `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`) to enable LLM synthesis; without a key, it returns deterministic tool results. This fallback is intentional and makes the statistical checks reproducible. The hosted LLM path uses supplied retrieved evidence and computed tool output; it is not a fully autonomous agent framework.

## Architecture decisions

- **Data:** COCO JSON is the single interchange format; IDs link annotations to images/categories. Structural validation catches missing fields and invalid references.
- **Preprocessing:** letterbox preserves aspect ratio and uses a common scale for boxes. RGB normalization follows ImageNet channel statistics. Affine transforms apply the same matrix to box corners.
- **CNN:** four stages increase channels 32→64→128→192 while downsampling. 3×3 convolutions capture local visual patterns; residual projections preserve gradient flow when dimensions change; global average pooling limits parameters.
- **Training:** manual epoch/batch loop, device placement, BCE multi-label objective, AdamW, validation loss scheduler and patience-based early stopping. Seeded split supports reproducibility.
- **Auditor:** deterministic Python functions compute class counts, box areas, small-box flags and metric summaries. The LLM receives retrieved annotation/metric snippets and tool results; it should not invent unsupported dataset claims.

## End-to-end evidence to include before submission

Run the commands above on your machine and paste the actual collection count, validation output, epoch logs, TensorBoard screenshot, and two auditor outputs here. Do not represent sample or expected output as a completed run. The assignment requests a private GitHub repository and sharing access with the recruiter.

## Limitations / next improvements

- Search-engine collection is best-effort and does not guarantee 150 usable, licensed images.
- Grounding DINO outputs need human quality review; prompt/category specificity matters.
- Current custom CNN is an image-level multi-label baseline, not bounding-box detection training. A detector-specific head/loss would be required to optimize localization.
- RAG uses lightweight annotation chunks and optional hosted synthesis; for larger datasets, add a persistent vector database and explicit provider tool-calling loop.
"# Assessment-task" 
