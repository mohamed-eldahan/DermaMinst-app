# DermaMNIST skin lesion classifier

A single-file Streamlit app. Upload a dermatoscopic image of a skin lesion and it sorts it
into one of seven classes: **akiec, bcc, bkl, df, mel, nv, vasc**. It shows the top class
with its confidence and the full seven-class probability bars.

The whole thing is one Python file and one process: the model loads in the app, there is no
API, no second server, nothing to run in parallel. That is what Streamlit Community Cloud
can host.

**It is not a diagnosis and not medical advice.** Details under [Limits](#limits).

## What the model is

- `torchvision.models.resnet50`, ImageNet weights loaded at train time, `fc` replaced with
  `Linear(2048, 7)`. The checkpoint in `models/` is a plain state_dict: 320 tensors,
  `fc.weight` is `[7, 2048]`, about 94 MB.
- The notebook's recipe, in two stages:
  1. Every parameter frozen, head only, 5 epochs, Adam, lr 1e-3.
  2. `layer3` at lr 1e-5, `layer4` at lr 1e-4, `fc` at lr 1e-4, 8 epochs.
  Class-weighted cross-entropy (weights from the training counts), mixed precision, batch
  64 for training, and the best epoch picked on validation **balanced** accuracy rather than
  plain accuracy, which matters on a dataset this imbalanced.
- Inference pipeline: resize to 224x224, `ToTensor`, ImageNet normalisation. That is the
  notebook's eval transform; the app reproduces it tensor for tensor on a DermaMNIST image
  (checked: identical output, max difference 0.0). DermaMNIST images are square, so for a
  square image the app's centre-crop step is a no-op; a non-square photo is centre-cropped
  to square first so the lesion fills the frame without being stretched.

## What it was trained on, and how well it does

- Dataset: **DermaMNIST** at size 64, part of MedMNIST+. 10,015 dermatoscopic images at
  64x64, derived from the HAM10000 collection. Split 7,007 train / 1,003 validation / 2,005
  test, the dataset's own fixed split.
- The seven classes are very uneven. Whole-dataset counts from the HAM10000 paper: akiec
  327, bcc 514, bkl 1,099, df 115, mel 1,113, nv 6,705, vasc 142. Test-split supports:
  akiec 66, bcc 103, bkl 220, df 23, mel 223, nv 1,341, vasc 29.
- **Notebook's saved outputs** (the run whose report is in the `.ipynb`): test accuracy
  **0.7840**, balanced accuracy **0.6847**. Per class, from its classification report:

  | class | precision | recall | f1 | support |
  | --- | --- | --- | --- | --- |
  | akiec | 0.381 | 0.682 | 0.489 | 66 |
  | bcc | 0.581 | 0.767 | 0.661 | 103 |
  | bkl | 0.635 | 0.600 | 0.617 | 220 |
  | df | 0.450 | 0.391 | 0.419 | 23 |
  | mel | 0.510 | 0.682 | 0.583 | 223 |
  | nv | 0.945 | 0.843 | 0.891 | 1341 |
  | vasc | 0.857 | 0.828 | 0.842 | 29 |

- **Measured with the checkpoint in `models/`:** this repo ships without the weights, so that
  number does not exist yet. Once you drop your `.pth` in, the app's About panel still quotes
  the notebook's 0.7840 until someone re-measures it. To re-measure, score the file over the
  full 2,005-image test split using the app's own pipeline (`prepare_image` then
  `EVAL_TRANSFORM`), and report both accuracy and balanced accuracy; if the two numbers
  disagree with the notebook, the checkpoint is not the run that produced the notebook's
  report, and the honest thing is to publish the measured one.

- **Where that sits.** The MedMNIST paper's own benchmark table for DermaMNIST reports
  ResNet-50 at 224 as 0.731 accuracy / 0.912 AUC, ResNet-18 at 224 as 0.754 / 0.920, and
  Google AutoML Vision as 0.768 / 0.914 on the same test split
  (https://medmnist.com/). So 0.784 is above all of those. It is not a like-for-like win:
  those baselines are trained from scratch on the dataset, while this run starts from
  ImageNet weights, and this run trains on 64px images upscaled to 224 rather than on
  224px source images. Read it as "fine-tuning a pretrained ResNet50 beats the paper's
  from-scratch baselines", which is the expected result, not as a new state of the art.

## Run it locally

```bash
cd derma-streamlit
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

It opens on http://localhost:8501. The first run takes a minute: torch is a large download,
and the checkpoint is about 94 MB.

## Put the weights in `models/`

The app looks for `*.pth` (or `*.pt`) inside `models/` next to `app.py`, and uses the most
recently modified one. Drop the file in and reload the page. This zip ships with `models/`
empty, so the page shows the "No checkpoint found" message until you add your file.

Three shapes are accepted, detected automatically:

1. A plain `state_dict`, which is what `torch.save(model.state_dict(), path)` writes. This is
   what the notebook saves, and what ships here.
2. A small wrapper dict such as `{"model_state_dict": ...}`, and keys carrying a leading
   `module.` from `nn.DataParallel`. Both are unwrapped.
3. A whole pickled model, from `torch.save(model, path)`. The app uses it directly; it needs
   the same torchvision version family to unpickle.

Anything else, a corrupt file, an unzipped checkpoint, a different number of classes or a
different backbone, produces a plain message in the app instead of a traceback.

**Never unzip a `.pth`.** It looks like a zip, because it is one, but torch needs the layout
intact. If you already unzipped one, you get a folder holding `data.pkl` and a `data/`
directory. Put that folder back together with:

```bash
python fix_unzipped_checkpoint.py models/<the unzipped folder>
```

That writes `models/<folder name>.pth`, a file torch can load again. The app also spots an
unzipped folder in `models/` and says so on the page.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repo. Commit `models/resnet50_dermamnist_best.pth` too: at
   about 94 MB it is under GitHub's 100 MB per-file limit, so no Git LFS is needed. If you
   would rather not carry 94 MB in git history, use Git LFS and point Community Cloud at the
   same repo. Do not deploy before the weights are in the repo: the app would start and show
   the "No checkpoint found" message.
2. Go to https://share.streamlit.io, click **New app**, pick the repo and branch, and set
   **Main file path** to `app.py`.
3. Deploy. No secrets, no API keys, no environment variables.
4. The first build takes a few minutes (installing CPU torch is the slow part). After that it
   starts in seconds.

`requirements.txt` points pip at the CPU-only torch wheel index, so the build does not pull
in the ~2 GB of CUDA libraries the default PyPI wheel brings. It also means inference runs on
the CPU: one image takes well under a second, so the free tier is enough.

## Files and where they go

| File | Path in the repo | What it is |
| --- | --- | --- |
| `app.py` | `app.py` (repo root) | The whole app: model build, checkpoint loading, UI. |
| `requirements.txt` | `requirements.txt` | Pinned packages for Community Cloud. |
| `README.md` | `README.md` | This file. |
| `resnet50_dermamnist_best.pth` | `models/resnet50_dermamnist_best.pth` | The trained weights, about 94 MB. Not in this zip; put your own file here. |
| `fix_unzipped_checkpoint.py` | `fix_unzipped_checkpoint.py` | Not used at runtime. Rebuilds a `.pth` from an unzipped checkpoint folder. |
| `.gitignore` | `.gitignore` | Python and venv noise. |
| `models/.gitkeep` | `models/.gitkeep` | Keeps the empty `models/` folder in git until the weights land. |

The app resolves `models/` relative to `app.py`, so the two must stay next to each other.

## Limits

- **Not a diagnosis, not medical advice.** It is a research model over a small, imbalanced
  research dataset. The MedMNIST authors say plainly that the collection is not intended for
  clinical use, and this app is not either.
- **Dermatoscopic images, not phone photos.** Every training image is a close-up taken with a
  dermatoscope. A phone photo of a lesion has different lighting, scale and framing, so expect
  worse than the number above.
- **Melanoma is one of the weak classes.** Recall 0.682 in the notebook's report: it misses
  roughly one melanoma in three on this test split. That is the class where a miss matters
  most clinically, which is the strongest argument for not treating any output as an answer.
- **`nv` dominates.** Two thirds of the dataset is melanocytic nevi and 1,341 of the 2,005
  test images are nevi. A model can look good on plain accuracy by being good at `nv` alone,
  which is why balanced accuracy is quoted next to it.
- **Small classes are noisy.** 23 dermatofibroma images in the test split means one image
  moves that class's recall by 4 points.
- **The class order in `app.py` must match the dataset's.** `akiec, bcc, bkl, df, mel, nv,
  vasc` is MedMNIST's label order. Reordering the list silently mislabels every prediction.

## Data and licence

- **DermaMNIST** comes from MedMNIST v2 (Yang et al., *Scientific Data* 2023,
  https://doi.org/10.1038/s41597-022-01721-8). The MedMNIST code is MIT licensed; the
  individual datasets keep the licence of their source.
- **HAM10000**, the source collection, is licensed **CC BY-NC 4.0** (non-commercial). Table 1
  of the data descriptor lists it as CC BY-NC 4.0, and the ISIC archive describes it the same
  way. So: use it for research and education with attribution, not commercially. Cite it as:

  > Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of
  > multi-source dermatoscopic images of common pigmented skin lesions. *Sci. Data* 5, 180161
  > (2018). https://doi.org/10.1038/sdata.2018.161

- The starting weights are torchvision's ResNet50, BSD-3-Clause. The fine-tuned weights are
  yours, under the non-commercial terms the data carries.

## If something goes wrong

- **"No checkpoint found in `models/`"**: the folder is empty, or the file is not a
  `.pth`/`.pt`. Drop the file in and reload.
- **"is an unzipped checkpoint"**: you unzipped the `.pth`. Run
  `python fix_unzipped_checkpoint.py models/<folder>`.
- **"This checkpoint outputs N classes"**: the head is not the 7-class head. Re-export from
  the notebook that trained it.
- **"This looks like a smaller ResNet"**: the head takes 512 features, so the file is a
  resnet18/34, not the resnet50 from the notebook.
- **"does not fit the ResNet50 architecture"**: usually a state_dict from a different
  backbone, or one saved mid-training with a wrapper. The message names the first mismatched
  key.
- **First page load is slow**: the container is installing torch on a cold start.
