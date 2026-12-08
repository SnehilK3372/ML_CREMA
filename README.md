# Image and audio feature extraction on CREMA-D

A machine learning course assignment (IIIT Delhi). It builds image and audio features by hand, implements PCA from scratch, and ends with a simple multimodal emotion classifier on the CREMA-D dataset.

The course staff wrote the notebook's structure and its fixed cells. I wrote the code in the `# YOUR CODE HERE` sections.

## What the notebook covers

| Part | What I implemented |
|---|---|
| 1. Data and utilities | CSV, image and audio loaders; a random number generator; min-max normalisation |
| 2. Image features | Resize, grayscale, RGB split, histogram, local binary patterns (LBP), Sobel edges, HOG |
| 3. Audio features | Resampling, zero-crossing rate, spectrogram, mel and log-mel spectrogram, constant-Q transform (CQT) |
| 4. PCA | PCA from scratch with NumPy (covariance matrix and `eigh`), applied to audio features of 1,000 random clips |
| 5. Audio EDA | Mean, standard deviation and variance of the same clips stored as WAV, MP3 and FLAC |
| 6. Image EDA | The same statistics for one MRI series stored as TIFF, PNG and JPEG |
| 7. Classification | Face crop (Haar cascade), Gabor, Hu-moment and colour features, fused with audio features, classified with linear regression on one-hot labels |

## Results saved in the notebook

- **PCA:** the components kept retain **95.89%** of the variance.
- **Classifier:** the final cell was not run in the saved copy, so the notebook records no accuracy. I don't report one here.

## Known limitations

- **Speaker leakage.** The train/test split is random by clip. CREMA-D has 91 actors, so the same voice and face appear in both sets, which inflates accuracy. A fair split groups clips by `actor_id` (for example `GroupShuffleSplit`).
- **Baseline model.** Linear regression on one-hot labels is a weak classifier. Logistic regression or a gradient-boosted model would be the next step.

## Run it

1. Download CREMA-D from [Kaggle](https://www.kaggle.com/datasets/orvile/crema-d-emotional-multimodal-dataset).
2. Arrange it the way the notebook expects:
   ```
   data/emotion/dataset_metadata.csv
   data/emotion/images/<id>.jpeg
   data/emotion/audio/<id>.wav
   data/audiocomp/{audiowav,audiomp3,audioflac}/
   data/imagecomp/<series>{,png,jpeg}/
   ```
3. Install `numpy pandas scipy librosa opencv-python scikit-learn matplotlib` and run `crema.ipynb` top to bottom.

## Files

- `crema.ipynb`: the whole assignment, with saved outputs.
