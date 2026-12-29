# PIGEOT: fusing visual and text clues for global image geolocation

PIGEOT starts from a scaled-down reproduction of PIGEON (Haas et al., CVPR 2024) and adds a text branch. Words read from signs, shop fronts and plates are combined with the image features before predicting a location.

## Why the reproduction is scaled down

PIGEON's code is public, but its weights, geocells and training data are not, and it was trained on about a million Street View images using four A100 GPUs. This project keeps PIGEON's method and makes three substitutions:

| PIGEON | Here | Reason |
|---|---|---|
| CLIP ViT-L/14-336 with the authors' own geographic pretraining | [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP), kept frozen | Same authors and same backbone, and it's public |
| ~1M Street View panoramas (their own collection) | A subset of [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) (single images) | Public, global, with GPS and admin labels |
| Geocells from GADM boundaries, OPTICS clustering and Voronoi | Geocells from OSV-5M's admin-1 region labels, k-means to split large regions | No shapefiles needed; same merge-small / split-large idea |

Haversine label smoothing (τ = 75 km) and the linear geocell head follow the paper.

## Try it on any photo

Double-click `run_app.bat`. It starts a local web page at http://127.0.0.1:7860 (only this computer can reach it) and opens it in the browser. The models take 30-60 s to load; after that, drop a JPEG, PNG or WebP photo on the page. Each photo takes 0.1-2 s. The page shows:

- the text OCR found, colour-coded as scene text (used), camera overlay or unreadable (both removed);
- the top five geocells on a map, the country the text points to, and any GeoNames place names it matched;
- for images from the OSV-5M test set (by file name, or the "Random test image" buttons), the true location and the error in km, next to the error of vision alone.

The map tiles come from OpenStreetMap, so the map needs internet; everything else runs offline. From a terminal, `scripts\predict.py photo.jpg` prints the same result. Both need the final run `pigeot_final` (step 9 below), the training embeddings and `data/geonames/cities500.txt`. Each result also shows the most similar training photo, which sets the exact position.

## Setup

Python 3.11 with a CUDA build of PyTorch 2.5 installed system-wide.

```powershell
python -m venv .venv --system-site-packages
.venv\Scripts\python -m pip install -r requirements.txt
```

Set `PIGEOT_DATA` or `PIGEOT_OUTPUTS` to keep data and outputs somewhere other than `data/` and `outputs/`.

## Pipeline

```powershell
# 1. Download ~200k train and ~45k test images (about 13 GB of zips, 16 GB with the CSVs)
.venv\Scripts\python scripts\download_osv5m.py --train-shards 0 1 2 3 --test-shards 0

# 2. How many images have readable text? Run this first: it sets how much the text branch can help
.venv\Scripts\python scripts\ocr_probe.py --split test --n 2000

# 3. StreetCLIP features for both splits
.venv\Scripts\python scripts\embed_streetclip.py --split train
.venv\Scripts\python scripts\embed_streetclip.py --split test

# 4. Vision-only baseline, plus the haversine-smoothing ablation
.venv\Scripts\python scripts\train_geocell.py --name vision_baseline
.venv\Scripts\python scripts\train_geocell.py --name no_smoothing --tau 0
```

```powershell
# 5. Text branch: multi-script OCR on every image (about 6 hours on an RTX 3060 laptop GPU; resumes if stopped)
.venv\Scripts\python scripts\ocr_extract.py --split test
.venv\Scripts\python scripts\ocr_extract.py --split train

# 6. Remove camera overlays, then build text features (with and without the overlay filter)
.venv\Scripts\python scripts\build_text_features.py
.venv\Scripts\python scripts\build_text_features.py --no-filter

# 7. Fusion models, evaluated overall and on images with and without scene text
.venv\Scripts\python scripts\train_fusion.py --mode vision --name f_vision
.venv\Scripts\python scripts\train_fusion.py --mode text   --name f_text
.venv\Scripts\python scripts\train_fusion.py --mode concat --name f_concat
.venv\Scripts\python scripts\train_fusion.py --mode late   --name f_late
.venv\Scripts\python scripts\train_fusion.py --mode gated  --name f_gated
.venv\Scripts\python scripts\train_fusion.py --mode gated  --name f_gated_raw --text-variant raw

# 8. Frozen vision head plus text -> country, and optionally GeoNames place names
#    (needs data\geonames\cities500.txt from https://download.geonames.org/export/dump/cities500.zip)
.venv\Scripts\python scripts\text_country_fusion.py --name tcf
.venv\Scripts\python scripts\text_country_fusion.py --gazetteer --name tcf_gaz

# 9. Final model: MLP geocell head, text and gazetteer, then retrieval refinement
.venv\Scripts\python scripts\train_fusion.py --mode vision --name v_mlp2048_d5_e20 --img-hidden 2048 --dropout 0.5 --epochs 20
.venv\Scripts\python scripts\text_country_fusion.py --vision-run v_mlp2048_d5_e20 --gazetteer --refine --name pigeot_final
.venv\Scripts\python scripts\text_country_fusion.py --vision-run f_vision --gazetteer --refine --name pigeot_linear_refine
```

Each training run writes `outputs/runs/<name>/metrics.json`, with the share of predictions within 1, 25, 200, 750 and 2,500 km, the mean and median error in km, and country accuracy.

## Text branch

OCR uses EasyOCR. Its CRAFT detector finds text boxes in any script, and ten recognisers read each box: Latin, Cyrillic, Arabic, Devanagari, Bengali, Simplified and Traditional Chinese, Japanese, Korean and Thai. The Latin reading is kept unless another recogniser reads mostly its own script with higher confidence, because every recogniser also knows English letters. Recognition is batched across images and sorted by crop width, which made it about six times faster.

Most text the OCR finds is not on signs. It's burned in by the capture device: timestamps, speeds, camera brands, contributor watermarks and sometimes GPS coordinates. Coordinates give the answer away, and a watermark ties an image to one contributor and so to one country. `pigeot/text.py` removes these with pattern rules (coordinates, dates, times, speeds, device names, emails), with strings that repeat across many training sequences at the frame edge, and with a confidence floor. The `--no-filter` variant keeps them, to measure how much they would inflate results.

Text features per image: a multilingual sentence embedding (paraphrase-multilingual-MiniLM-L12-v2), a Unicode script histogram, each recogniser's confidence, `langid` language probabilities, and box statistics. In late and gated fusion, an image without scene text gets the image branch's prediction unchanged.

`scripts/text_country_fusion.py` keeps the vision head fixed and adds two terms to its geocell scores on images with text: the log-probability of each cell's country from a text-to-country classifier, and, with `--gazetteer`, a density over cells from place names matched against GeoNames (`pigeot/gazetteer.py`). Their weights are chosen on the validation split, which neither model was trained on.

## Improvements over the PIGEON-style baseline

Two changes to the vision side, both tuned on the validation split only:

- **MLP geocell head.** PIGEON puts one linear layer on the frozen features. A hidden layer of 2,048 units with dropout 0.5, trained for 20 epochs (`--img-hidden 2048`), separates the 960 cells better.
- **Retrieval refinement** (`pigeot/refine.py`). A geocell is a region, and predicting its centre costs up to a few hundred km. PIGEON refines within cells using its training images; this follows the same idea in a simpler form. Among the training images in the top 10 cells, the one with the best `log p(cell) + cosine similarity / 0.02` (StreetCLIP features) gives the final position. No test image shares a sequence with the training set, so this is not finding near-copies of the same drive, but for 63% of test images some training photo was taken within 25 km.

### Results on all 50k test images

| Model | Within 25 km | 200 km | 750 km | 2,500 km | Median km | Country acc. |
|---|---|---|---|---|---|---|
| PIGEON-style baseline (linear head, cell centre) | 2.4% | 33.1% | 66.0% | 85.6% | 383 | 66.9% |
| + text and gazetteer (`tcf_gaz`) | 2.4% | 33.1% | 66.0% | 85.7% | 382 | 66.9% |
| MLP head (cell centre) | 2.5% | 35.1% | 68.0% | 86.6% | 350 | 68.3% |
| Linear head + text + refinement (`pigeot_linear_refine`) | 13.3% | 42.3% | 69.0% | 86.5% | 297 | 70.7% |
| **PIGEOT: MLP head + text + refinement (`pigeot_final`)** | **13.5%** | **43.2%** | **69.9%** | **86.9%** | **283** | **71.2%** |

Against the baseline, a paired bootstrap over test images gives 95% intervals of -106 to -95 km for the median, +10.8 to +11.5 points within 25 km and +3.6 to +4.3 points within 750 km. 30,090 test images move closer and 19,910 move farther. The demo app (`run_app.bat`) runs `pigeot_final`.

### Text branch results on the 50k test images

Scene text survives the overlay filter in 2.2% of test images (1,111) and 4.5% of training images. The table covers those 1,111 images. On all 50k images every model is within 0.3 points of vision alone.

| Model | Median km | Within 750 km | Country acc. |
|---|---|---|---|
| Vision only | 411 | 65.1% | 70.6% |
| Text only (`f_text`) | 7,491 | 8.3% | 16.3% |
| Concat / late / gated, trained jointly | 446 / 481 / 464 | 63.5 / 61.9 / 62.7% | 69.9 / 69.0 / 68.8% |
| Frozen vision + text -> country (`tcf`) | 402 | 65.7% | 71.0% |
| ... + GeoNames place names (`tcf_gaz`) | 397 | 66.2% | 71.5% |

Joint fusion hurts: about 9k training images have text, too few for 960 cells, and the gate is fitted on images the text head has memorised. The text-to-country classifier reaches 36.8% on validation but 17.6% on test. The validation drives are held out from training, but they come from the same contributors and often the same towns, so they share shop names and local words that don't carry over to the test split. The validation set is also small (435 images with text), and the best epoch was picked on it, which flatters it. For `tcf_gaz` a paired bootstrap gives a 95% interval of +0.2 to +2.0 points within 750 km and -39 to +1 km for the median, so the gain is small and only just clear of zero. Gazetteer matches are rare and imprecise: 13.6% of test images with text match a place name, and the largest matching place is in the right country 25-35% of the time, since most sign text is shop names and common words.

## Layout

```
pigeot/geo.py          haversine distance and evaluation metrics
pigeot/geocells.py     semantic geocells from admin labels
pigeot/text.py         overlay filter and script features for OCR text
pigeot/gazetteer.py    GeoNames place-name matching
pigeot/refine.py       retrieval refinement inside the top geocells
scripts/               download, OCR, embedding, text features, training
scripts/predict.py     the full model on one image; scripts/app.py serves it as a web page
run_app.bat            double-click to start the web page
data/                  OSV-5M subset and GeoNames (not in git)
outputs/               embeddings, geocells, runs (not in git)
```

## Licences

OSV-5M is CC BY-SA 4.0. StreetCLIP is CC BY-NC 4.0, so non-commercial use only.
