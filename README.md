# simple-256p-vae-model

A small convolutional variational autoencoder (VAE) that squeezes a 256×256 RGB
face image into a 50-number latent vector and rebuilds the image from it. It is
a learning project: one PyTorch notebook, trained on CelebA, with the trained
weights included. The notebook also has a codec that stores the latent vector
as a file of about 30 bytes, checks the file size against what the coding
model predicts, and compares the result with PCA, JPEG and PNG.

## What it showed

All numbers are from 5,000 validation faces the model never trained on. A ± is
the standard deviation over the faces.

### The model

After 32 epochs on 30,000 CelebA faces, the model rebuilds held-out faces as
blurry but recognisable versions of the originals. Pose, hair outline, skin
tone and background colour survive; eyes, teeth and hair texture do not. The
notebook shows four validation faces beside their reconstructions.

| Measure | Value |
| --- | --- |
| Rate: KL term per face | 202.3 ± 17.7 bits (25.3 bytes, 0.0031 bits per pixel) |
| Distortion: PSNR, decoded from the latent mean | 19.89 ± 1.96 dB |
| Latent dimensions in use | 50 of 50, each costing 3.5 to 6.9 bits |

The rate is what the loss charges for the latent, converted from nats to bits.
It is the model's claim about what a face costs.

The validation loss at the last epoch was 2,402.00 and the training loss
2,183.26. The loss adds squared error to the KL term, so its value is not a
size in bits.

### The codec

`compress` rounds each latent mean to a grid of width 0.2 and entropy-codes the
integers with the range coder from the `constriction` library. The coder is
driven by a coding table, which gives a probability to every integer in every
dimension. `decompress` is given only the bytes, the model, the coding table
and the grid width. For all 5,000 faces it recovered exactly the integers that
were encoded, and the reconstruction has a PSNR of 19.83 ± 1.94 dB.

With the N(0, 1) prior as the coding table, one file per face is 29.5 ± 2.1
bytes (24 to 40). The coder writes whole 32-bit words, so a single file is
rounded up to a multiple of 4 bytes, which costs 16 bits per file on average.
To keep that padding out of the measurements below, the notebook codes all
5,000 faces into one stream, which is padded once.

### Predicted against actual bits

The predicted size is the sum of -log2 P(k) over the integers, with P(k) read
from the coding table. The actual size is the length of the stream.

| Coding table | Predicted, bits per face | Actual, bits per face | Stream, bytes | Actual minus predicted, whole stream |
| --- | --- | --- | --- | --- |
| Prior N(0, 1) | 219.90 ± 14.11 | 219.90 | 137,440 | 43 bits |
| Histogram of the training latents | 217.77 ± 13.77 | 217.77 | 136,108 | 38 bits |
| Gaussian fitted to the training latents | 217.80 ± 13.72 | 217.81 | 136,132 | 44 bits |

For every table the stream is within 44 bits of the prediction over all 5,000
faces, which is under 0.01 bits per face.

The notebook predicts the saving from the prior to the histogram before it
codes any validation face with the new tables. From the 30,000 training faces
alone, KL(histogram || prior) is 2.30 bits per face. The measured saving on the
validation faces is 2.13 bits per face. Some shortfall is expected: the table
adds one to every count so that unseen values can still be coded, and the
validation faces are not the faces the histogram was fitted on.

The loss claims less than the codec needs. Its rate of 202.3 bits pays for a
latent sampled from the posterior, which reconstructs at 19.83 dB. The codec
reaches the same 19.83 dB with 217.8 bits per face at best, which is 15.5 bits
or 7.6% more. Why rounding and coding costs more than the loss claims has not
been analysed here.

### Against PCA, JPEG and PNG

PCA is the classical way to store a face in a few numbers. It was fitted on
the same 30,000 training faces, keeping 200 components. Its coefficients go
through the same codec as the VAE's latents: they are rounded to a grid and
range-coded with a Gaussian table fitted on the training faces. PCA-50 keeps
the first 50 components, the same count as the VAE's latent. PCA-200 keeps all
200. For each VAE grid width, the PCA grid width was set so that both cost the
same bytes per face.

| Bytes per face | Method | PSNR, dB | MS-SSIM | Faces where it beats the VAE on PSNR | On MS-SSIM |
| --- | --- | --- | --- | --- | --- |
| 33.5 | VAE | 19.87 ± 1.95 | 0.673 ± 0.078 | | |
| 33.5 | PCA-50 | 19.46 ± 1.87 | 0.648 ± 0.071 | 24% | 17% |
| 33.5 | PCA-200 | 20.57 ± 1.38 | 0.697 ± 0.053 | 82% | 69% |
| 27.2 | VAE | 19.83 ± 1.94 | 0.672 ± 0.078 | | |
| 27.2 | PCA-50 | 19.44 ± 1.86 | 0.647 ± 0.071 | 25% | 18% |
| 27.2 | PCA-200 | 20.06 ± 1.33 | 0.677 ± 0.055 | 60% | 52% |
| 19.0 | VAE | 19.55 ± 1.83 | 0.667 ± 0.077 | | |
| 19.0 | PCA-50 | 19.30 ± 1.80 | 0.642 ± 0.071 | 34% | 18% |
| 19.0 | PCA-200 | 19.25 ± 1.28 | 0.648 ± 0.060 | 33% | 28% |
| 13.1 | VAE | 18.69 ± 1.58 | 0.650 ± 0.077 | | |
| 13.1 | PCA-50 | 18.82 ± 1.62 | 0.627 ± 0.070 | 60% | 21% |
| 13.1 | PCA-200 | 18.49 ± 1.28 | 0.620 ± 0.065 | 36% | 18% |

- **Against PCA with the same 50 numbers,** the VAE is better on both measures
  at 19 bytes and above. At 13 bytes PCA-50 has the higher PSNR and the VAE the
  higher MS-SSIM.
- **Against PCA with 200 components,** the VAE loses on both measures at 27
  bytes and above, and wins at 19 and 13 bytes. PCA-200 keeps improving with
  more bytes, reaching 22.5 dB at 98 bytes. The VAE stops at 19.9 dB however
  fine the grid.
- **JPEG at its smallest setting** (quality 1) takes 955 bytes per face, about
  35 times the VAE's 27, for 22.67 ± 0.84 dB and an MS-SSIM of 0.791.
- **PNG,** which is lossless, averages 74,055 bytes per face.

The last cell of the notebook plots bytes against PSNR and MS-SSIM for the
VAE, both PCAs and JPEG.

### What it cannot do

This is not a practical image compressor. The file is tiny, but the weights
needed to decode it are 17 MB, and the output is too blurry for real use. The
PCA decoder is larger still: its 200 axes take 157 MB.

## Model

- **Encoder:** two convolution and max-pool stages reduce the image to 2,048
  features. A linear layer (2,048 to 1,000) then feeds two heads that give the
  mean and log-variance of a 50-dimensional Gaussian.
- **Decoder:** two linear layers (50 to 1,000 to 2,048), then four transposed
  convolutions back up to 3×256×256.
- **Loss:** summed squared error plus KL divergence to a standard normal
  prior, with equal weight (β = 1), averaged per image.
- **Size:** 4,252,483 parameters.

## Training

- **Data:** [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) aligned
  faces. The first 30,000 images of the train split are used for training and
  the first 5,000 of the validation split for validation.
- **Preprocessing:** centre crop to 178×178, resize to 256×256, scale to [0, 1].
- **Optimiser:** AdamW with weight decay 1e-4 and a one-cycle learning-rate
  schedule peaking at 1e-3.
- **Schedule:** 32 epochs at batch size 32. This took about 7 minutes on an
  Apple-silicon Mac using MPS.
- **Seed:** 0, set at the start of the training cell.

## Reproducing the numbers

With Python 3.13:

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace vae_compressor.ipynb
```

The second command retrains from the seed, overwrites `model.ptk` and re-runs
every cell, which takes about 13 minutes on an M2 Pro. The data cell downloads
CelebA (about 1.4 GB) to
`~/datasets/celeba` on first use. If the download fails because of the Google
Drive quota, put the CelebA files in that folder by hand.

The training log should end at or very near `val 2402.00`, and the later cells
should print the numbers in the tables above.

Runs on the same Mac (M2 Pro, MPS) usually repeat exactly, but not always. Of
eight full runs, four of them in clean environments built from
`requirements.txt`, seven produced a byte-identical `model.ptk`. In at least
one of those seven, the logged training loss of two epochs came out 0.3 higher
although the weights were identical. The eighth run drifted from epoch 22 and
ended at `val 2402.07`, with the same rate, PSNR and file size to the digits
shown. The cause is not known. Other hardware has not been tested. The seed
only applies when the notebook is run from the top.

## Using the included weights

Open `vae_compressor.ipynb` and run every cell except the training cell (the
one that prints the epoch log). The cell after it loads `model.ptk`, recomputes
the validation loss and stops with an error if it is more than 0.1% away from
the loss stored in the checkpoint.

To reconstruct your own picture, set `SAMPLE_PATH` in that cell to an image
file. The image is centre-cropped to a square and resized to 256×256.

## Files

| File | Contents |
| --- | --- |
| `vae_compressor.ipynb` | Model, training loop, reconstruction demo, codec, and the comparisons with PCA, JPEG and PNG, with saved outputs |
| `model.ptk` | Trained weights from the run recorded in the notebook, with its validation loss, loadable with `load_model()` |
| `requirements.txt` | Package versions the notebook was last run with |

## Licence

The code is under the [MIT licence](LICENSE).

CelebA is released for non-commercial research use only. That restriction also
applies to `model.ptk`, which was trained on it, and to the CelebA faces shown
in the notebook output.
