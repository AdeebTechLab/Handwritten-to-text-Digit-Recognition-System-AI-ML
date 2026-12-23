# InkSight AI — Handwritten Digit Recognition System

InkSight AI reads handwriting. The assignment core reads one digit
from 0 to 9: draw it on the canvas, **or write it on paper and show
it to your camera**. A convolutional neural network (CNN) trained on
the MNIST dataset then tells you in plain words which digit you
wrote or showed, how confident it is, and what its next best guesses
were.

There is **only one writing page** and no mode to select. Write
anything - a digit, a full number (2026), English words or your
name (MUHAMMAD AKHTAR), one sign (% or @), or your signature
pattern - press **Recognise**, and the system **auto-detects the
type** and shows the result. Signature enrollment is a small
expander on the same page; samples stay only on this computer.

Every prediction is added to a history list with its confidence and
time, so you can test the model again and again and watch how it does.

![InkSight AI logo](assets/logo.png)

## Features

- A workspace layout with a sidebar of three pages only:
  **Auto detect** (the one writing page), **History**, and
  **Model information**
- Large drawing canvas that works with a mouse or touch
- Input choice on the same page: **Draw**, **Camera**, or
  **Upload** - only the input source is selected, never the type
- Pen and eraser tools, with adjustable brush size
- Clear canvas button
- Result panel says **"You wrote: 7"** in plain words, with the digit
  very large, a confidence percentage, and confidence bars for the
  top guesses
- Your own drawing is shown in the result panel next to the cleaned
  28×28 image the model saw, so you can compare your handwriting with
  the answer. History entries keep the drawing thumbnail too
- Full confidence scores for all 10 digits, one click away
- Low-confidence warning that asks for a clearer drawing instead of
  pretending the answer is certain
- Prediction history page with a table of digit, confidence, source
  (Drawn/Camera/Upload), and time, plus a total count and a
  clear-history button
- Model information page with the real training metrics, architecture,
  and report charts from `reports/`
- Empty-canvas handling: pressing Predict with nothing drawn shows a
  helpful message, not a random guess
- A real trained model. Nothing is hardcoded; every answer comes from
  the CNN in `model/inksight_cnn.keras`
- **Auto-detected Number:** write a full number with separated digits;
  each digit is read by the same CNN and joined, leading zeros are
  kept, per-digit confidence is shown, and the number is also written
  in English words (large values up to quadrillions and beyond)
- **Auto-detected English words:** separated capital letters are read
  by a CNN trained on EMNIST Letters; a number written in words
  (TWENTY FIVE) also shows its numeric value, and a clearly labelled
  typed converter does the same for typed words
- **Auto-detected Sign:** one sign at a time from
  `+ - = % @ # $ ? ! * / . , : ; ( )`, shown large with its English
  name and top alternatives
- **Auto-detected Signature pattern:** enroll your signature
  pattern by writing it 5 times in the expander on the Auto page;
  samples stay only on this computer in `data/signature/`; later
  writing is auto-detected as your signature and matched to your
  name with a similarity score
- When two readings are close, the result shows an "Also
  possible" line instead of pretending certainty
- Every result joins the same history, labelled by detected type
  and source

## Model

- **Dataset:** MNIST — 60,000 training images, 10,000 test images
- **Architecture:** CNN with three convolution blocks
  (32 → 64 → 128 filters), a 128-unit dense layer, dropout, and a
  10-way softmax output
- **Augmentation:** small random shifts, rotations, and zooms during
  training, so real canvas drawings are recognised well and not only
  neat dataset images
- **Test accuracy:** 98.89% on the 10,000 unseen MNIST test
  images (see `model/metrics.json` for the exact run)

Training charts, sample predictions, and a confusion matrix are in the
`reports/` folder.

## Hybrid models and measured accuracy

The figures below are measured on held-out test data and shown
exactly as measured, with the writing guidance that works best.
No mode is claimed perfect.
Full details are in `model/hybrid_metrics.json` and
`reports/hybrid_evaluation.json`, and on the Model information page.

- **English letters:** CNN trained on EMNIST Letters (124,800 real
  handwriting samples, upper/lower case merged). Test accuracy
  **94.94%** on 20,800 held-out EMNIST letters. Separated
  capital letters only; joined/cursive writing is not supported.
- **Full numbers:** the digit CNN above, one separated digit at a
  time. On composed test numbers, per-digit accuracy was
  **97.63%** and full-number exact match was
  **93.33%** (exact match falls as numbers get longer,
  because every digit must be read correctly).
- **Signs:** no public handwritten-signs dataset exists, so the sign
  CNN is trained on rendered font signs with handwriting-style
  variation. Test accuracy **97.24%** on held-out fonts, and
  **90.98%** on hand-drawn style stroke samples.
- **Signature pattern:** shape-similarity matching against your
  locally enrolled samples, match level 70%. This is
  pattern matching for this project only — not identity proof and
  not legal or security verification.

## Using the camera

1. On the **Auto detect** page, select **Input: Camera**.
2. Write with a dark marker or pen on plain white paper.
3. Hold the paper in the centre of the camera view, in good light,
   so the writing fills most of the photo.
4. Take the photo and press **Recognise**. The result panel shows
   the detected type and the answer, with your photo next to it.

Your browser will ask for camera permission — press **Allow**. The
camera works when the app runs on your own computer (localhost) or on
an HTTPS website; browsers block cameras on plain HTTP addresses. If
the camera is not available, the **Upload photo** page runs the exact
same detection on a photo file.

Tips for a correct reading: one digit only, thick dark ink, plain
paper with no lines or other writing, digit big in the frame, and
even light with no strong shadow across the digit. If the photo is
blank, too dark, or unclear, InkSight says so and tells you how to
retake it instead of guessing.

## How a drawing becomes a prediction

MNIST digits are small, centred, and white on black. A canvas drawing
is large, anywhere on the board, and black on white. Before prediction,
`src/preprocessing.py` bridges that gap:

1. Extract the ink from the canvas image
2. Check the canvas is not empty
3. Crop tightly around the ink
4. Scale the crop into a 20×20 box, keeping its shape
5. Centre it in a 28×28 frame, aligned by centre of mass — the same
   way MNIST itself was centred
6. Normalise pixel values to 0.0–1.0

That is why you can draw a digit big or small, in a corner or in the
middle, and still get a sensible answer.

Camera and uploaded photos get one extra step first: the photo is
compared with a blurred copy of itself to find ink even under uneven
light, small specks and border artefacts are removed, and the largest
ink region is kept as the digit. From there the same centring
pipeline above takes over.

## Project structure

```
inksight-ai-digit-recognition/
├── app.py                  Streamlit workspace (the page you see)
├── train_model.py          Trains the digit CNN and writes the reports
├── train_hybrid_models.py  Trains the letters and signs CNNs
├── requirements.txt        Pinned Python packages
├── assets/
│   ├── logo.svg            InkSight logo (self-hosted, no CDN)
│   ├── logo.png            Logo for documents
│   └── favicon.png         Browser tab icon
├── src/
│   ├── auto_detect.py      One-page type detection + routing
│   ├── preprocessing.py    Canvas drawing -> 28x28 model input
│   ├── model_service.py    Model loading and prediction
│   ├── hybrid_common.py    Character segmentation for hybrid modes
│   ├── hybrid_number.py    Full-number reading + number in words
│   ├── hybrid_words.py     English letters CNN + words-to-value
│   ├── hybrid_signs.py     Signs CNN
│   ├── hybrid_signature.py Local signature pattern enroll/check
│   └── ui.py               Professional Workspace styling and panels
├── model/
│   ├── inksight_cnn.keras  Trained digit model
│   ├── letters_cnn.keras   Trained English letters model
│   ├── signs_cnn.keras     Trained signs model
│   ├── metrics.json        Digit test accuracy and training details
│   └── hybrid_metrics.json Hybrid measured results per mode
├── reports/                Training charts and evaluation reports
├── scripts/
│   ├── evaluate_canvas_pipeline.py
│   ├── evaluate_photo_pipeline.py
│   └── evaluate_hybrid.py  Measured hybrid accuracy per mode
├── data/signature/         Your enrolled signature (local only,
│                           git-ignored, never shipped in a ZIP)
└── tests/                  Unit and pipeline tests
```

## Run it on Windows

You need Python 3.12 installed. Then, in PowerShell, from the project
folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`.
Open it in your browser, draw a digit, and press **Recognise**.
Press `Ctrl+C` in PowerShell to stop the app.

If PowerShell refuses to activate the virtual environment, run this
once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Deployment

InkSight AI deploys as **one Streamlit app**. The same `app.py`
serves the frontend page and runs the backend models, so the
frontend and backend are not deployed separately. There is no
separate frontend to put on Vercel: the drawing canvas, camera,
upload, and prediction all live in this one Streamlit app, and
the trained model files in `model/` must sit next to it.

**Recommended host: Streamlit Community Cloud** (free, connected
directly to this GitHub repository). It fits this project better
than a small general web server because TensorFlow is heavy and
needs more memory than a 512 MB free plan gives.

The app needs **no API key and no database**. The only setting
below turns signature enrollment off on the public website, for
the privacy reason explained at the end of this section.

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub. The model files in `model/`
   are part of the repository and must be pushed with it.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign
   in with GitHub, and choose **Create app**.
3. Select this repository, branch `main`, and main file path
   `app.py`.
4. Open **Advanced settings** and choose **Python 3.12**. This
   project pins Python 3.12 (`.python-version`) because
   TensorFlow 2.18 and the other pinned packages in
   `requirements.txt` are tested on it.
5. In the **Secrets** box in Advanced settings, add this one
   line, then save:

   ```toml
   INKSIGHT_PUBLIC_HOSTING = "1"
   ```

6. Choose **Deploy**. The first build takes several minutes
   because TensorFlow is a large package. Streamlit Cloud reads
   `requirements.txt` and `.streamlit/config.toml` from the
   repository by itself; no other config file is needed.
7. When the app opens, verify it like a visitor: draw one big
   digit and press **Recognise**, then test **Upload** with a
   photo of a handwritten digit, then test **Camera** and press
   **Allow** when the browser asks. The camera works on the
   deployed site because Streamlit Cloud serves it over HTTPS;
   browsers block cameras on plain HTTP addresses.

### Free plan: what to expect

- The free app sleeps after a period with no visitors. The next
  visitor sees a wake-up screen and waits while the app and the
  models load again. This is normal on the free plan, not an
  error.
- TensorFlow plus three CNN models is heavy. The first
  prediction after waking is slower than later ones, and a very
  busy moment can make the app restart. If that happens often,
  the app needs a larger hosting plan; the code does not change.
- History lives in each visitor's browser session. Refreshing
  the page starts a fresh history, for every visitor separately.

### Signature enrollment on the public website

Signature samples are stored in `data/signature/` on the disk of
the computer running the app. On your own computer that is
private and correct. On a public cloud host, that same folder
would be shared by every visitor — anyone could replace or
delete the enrolled pattern — and the cloud disk is wiped
whenever the app restarts, so the pattern would also disappear
without warning.

That is why `INKSIGHT_PUBLIC_HOSTING = "1"` turns enrollment off
on the deployed site, and the page says so plainly. Signature
enrollment and checking remain a local feature: run the app on
your own computer, and samples stay only on that computer. Never
commit `data/signature/` to GitHub.

### Alternative: Render

`render.yaml` in this repository contains a ready Render setup
(one web service, `streamlit run app.py` on Render's `$PORT`,
health check `/_stcore/health`, and
`INKSIGHT_PUBLIC_HOSTING=1` already set). In Render, choose
**New → Blueprint** and select this repository. Honest limit:
the free Render plan has 512 MB of memory, and TensorFlow may
run out of memory or start very slowly there. Use Render only
with a larger plan, or stay with Streamlit Community Cloud.

## Retrain the model

```powershell
python train_model.py
```

This downloads MNIST on first run, trains the CNN, saves the model to
`model/inksight_cnn.keras`, writes fresh metrics, and regenerates the
charts in `reports/`. Use `--epochs` to change the training length,
for example `python train_model.py --epochs 8`.

To retrain the hybrid letters and signs models:

```powershell
python train_hybrid_models.py
python scripts\evaluate_hybrid.py
```

The first command downloads the EMNIST archive (about 536 MB) once
into `data_cache/` for the letters model, generates the signs
training images, and writes both models plus
`model/hybrid_metrics.json`. The second command measures number,
words, signs, and signature performance and writes
`reports/hybrid_evaluation.json`.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover empty-canvas rejection, preprocessing shape and
centring, position/size independence, and an end-to-end prediction
from a hand-drawn digit.

To check the full canvas path on real data — MNIST digits pasted onto
a large board at random sizes and positions, then preprocessed and
predicted exactly like the app does:

```powershell
python scripts\evaluate_canvas_pipeline.py --samples 200
python scripts\evaluate_photo_pipeline.py --samples 200
```

The second script imitates camera photos — digits on paper with
rotation, shadow, and noise — and measures detection accuracy on
them. On the shipped model these checks scored 198 of 200 for
canvas-style input and 190 of 200 for synthetic paper photos;
see `reports/canvas_pipeline.json` and `reports/photo_pipeline.json`. A real webcam capture should still be tried once on your own
PC, since camera permission and lighting depend on your machine.

## Honest limitations

- Auto-detect decides the type from model confidences and writing
  shape. Genuinely ambiguous shapes exist (a lone B can look like
  a 6, a lone S like a 5, / like 1); close readings show an
  "Also possible" line.
- Numbers and words work best **separated**: digits and capital
  letters with a small gap between them, in one line. Letters that
  touch through a thin bridge (like H-T-A joined by the crossbar)
  are split apart before reading, and a lowercase letter drawn in
  two pieces (like k) is merged back together, but fully joined or
  cursive writing can still merge into one shape and be misread;
  the app warns when characters look joined.
- English words reading uses separated capital letters. Joined or
  cursive handwriting is not supported, and names with unusual
  spellings can have a letter misread — per-letter confidence chips
  show which letter is weak.
- Sign reading recognises one sign at a time from the supported set. Comma
  and semicolon are the hardest signs (small marks, easily confused
  with a dot); draw them big with a clear tail. Its
  training data is synthetic (rendered fonts with handwriting-style
  variation), so real handwriting can differ from the measured
  test figures.
- Signature pattern matching compares shapes. A careful copy could
  match and a rushed genuine signature could miss. It is not
  identity proof and not legal or security verification.
- **Signature privacy:** enrolled samples live only in
  `data/signature/` on this computer. The app never uploads them.
  That folder is git-ignored and excluded from ZIPs; do not add it
  to GitHub or share it. Use **Delete enrolled pattern** to remove
  it. On the public deployed website enrollment is turned off
  (`INKSIGHT_PUBLIC_HOSTING`), because a cloud disk is shared by
  all visitors and wiped on restart — see "Deployment" above.
- Very unclear handwriting can still be misread. When the model is
  unsure, the app says so and asks for a clearer drawing.
- History lives in the browser session. Refreshing the page starts a
  fresh history.

## Technologies

Python · TensorFlow/Keras · NumPy · Matplotlib · Streamlit · MNIST · EMNIST
