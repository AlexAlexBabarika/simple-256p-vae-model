# simple-256p-vae-model

A small convolutional variational autoencoder (VAE) that squeezes a 256×256 RGB
face image into a 50-number latent vector and rebuilds the image from it. It is
a learning project: one PyTorch notebook, trained on CelebA, with the trained
weights included. The notebook also has a codec that stores the latent vector
as a file of about 30 bytes.

## What it showed

After 32 epochs on 30,000 CelebA faces, the model rebuilds held-out faces as
blurry but recognisable versions of the originals. Pose, hair outline, skin
tone and background colour survive; eyes, teeth and hair texture do not. The
notebook shows four validation faces beside their reconstructions.

Measured on 5,000 validation images the model never trained on, as the mean ±
standard deviation over the faces:

| Measure | Value |
| --- | --- |
| Rate: KL term per face | 202.3 ± 17.7 bits (25.3 bytes, 0.0031 bits per pixel) |
| Distortion: PSNR, decoded from the latent mean | 19.89 ± 1.96 dB |
| Latent dimensions in use | 50 of 50, each costing 3.5 to 6.9 bits |
| Codec, one file per face, grid width 0.2 | 29.5 ± 2.1 bytes (24 to 40) |
| Codec, all 5,000 faces in one stream | 219.90 bits per face (27.49 bytes) |
| Predicted by the coding model | 219.90 ± 14.11 bits per face |
| PSNR after the codec round trip | 19.83 ± 1.94 dB |

The rate is what the loss charges for the latent, converted from nats to bits.
It is the model's claim about what a face costs.

The file size is measured. `compress` rounds each latent mean to a grid of
width 0.2 and entropy-codes the integers under the N(0, 1) prior, using the
range coder from the `constriction` library. `decompress` is given only the
bytes, the model and the grid width. For all 5,000 faces it recovered exactly
the integers that were encoded.

The coder writes whole 32-bit words, so a single file is rounded up to a
multiple of 4 bytes. That costs 16 bits per file on average: 29.5 bytes
against a predicted 27.5. To take the padding out of the measurement, the
notebook also codes all 5,000 faces into one stream, which is padded once. The
prediction is the sum of -log2 P(k) over the same integers, with P(k) taken
from the prior. The stream is 137,440 bytes, which is 38 bits longer than
predicted in total, so predicted and actual size agree to within 0.01 bits per
face.

The codec's 219.90 bits per face is a different number from the 202.3-bit rate
the loss claims. That gap has not been analysed yet.

The validation loss at the last epoch was 2,402.00 and the training loss
2,183.26. The loss adds squared error to the KL term, so its value is not a
size in bits.

This is not a practical image compressor. The latent vector is tiny, but the
weights needed to decode it are 17 MB, and the output is too blurry for real
use.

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
every cell. The data cell downloads CelebA (about 1.4 GB) to
`~/datasets/celeba` on first use. If the download fails because of the Google
Drive quota, put the CelebA files in that folder by hand.

The training log should end at or very near `val 2402.00`, and the measurement
and codec cells should print the numbers in the table above.

Runs on the same Mac (M2 Pro, MPS) usually repeat exactly, but not always. Of
six full runs, three of them in clean environments built from
`requirements.txt`, five produced a byte-identical `model.ptk`. The other
drifted from epoch 22 and ended at `val 2402.07`, with the same rate, PSNR and
file size to the digits shown. The cause is not known. Other hardware has not
been tested. The seed only applies when the notebook is run from the top.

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
| `vae_compressor.ipynb` | Model, training loop, reconstruction demo, measurements and codec, with saved outputs |
| `model.ptk` | Trained weights from the run recorded in the notebook, with its validation loss, loadable with `load_model()` |
| `requirements.txt` | Package versions the notebook was last run with |

## Licence

The code is under the [MIT licence](LICENSE).

CelebA is released for non-commercial research use only. That restriction also
applies to `model.ptk`, which was trained on it, and to the CelebA faces shown
in the notebook output.
