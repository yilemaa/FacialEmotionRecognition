# Facial Emotion Recognition

This project started as a course group project on classifying **facial expressions** in 48×48 grayscale images into seven emotions: *angry, disgust, fear, happy, sad, surprise, neutral*. It compares a classical pipeline (**PCA + SVM**) with a **convolutional neural network (CNN)**. I wrote up the CNN experiments as a sole-author conference paper.

## Publication

**Yile Ma.** "Convolutional Neural Networks-based Evaluation for the FER-2013 and Revised CK+ Datasets." *2024 International Conference on Electronics and Devices, Computational Science (ICEDCS)*, IEEE, 2024. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/10834833) · DOI: [10.1109/ICEDCS64328.2024.00020](https://doi.org/10.1109/ICEDCS64328.2024.00020)

```bibtex
@inproceedings{ma2024fer,
  author    = {Ma, Yile},
  title     = {Convolutional Neural Networks-based Evaluation for the {FER-2013} and Revised {CK+} Datasets},
  booktitle = {2024 International Conference on Electronics and Devices, Computational Science (ICEDCS)},
  publisher = {IEEE},
  year      = {2024},
  doi       = {10.1109/ICEDCS64328.2024.00020}
}
```

**Motivation:** emotion recognition is useful for human-computer interaction (e.g. apps that adapt content to the user's mood), social robots that respond to emotions, and research on emotion and mental health.

<!-- Add a figure here, e.g. the t-SNE plot or the CNN confusion matrix -->

## Datasets

- **FER2013**: about 35,000 labeled 48×48 grayscale face images (`fer2013.csv`, also unpacked into `fer_2013/train` and `fer_2013/test`).
- **CK+ (extended)**: a smaller, lab-controlled expression dataset (`ckextended.csv`). `data_process.ipynb` removes label 7 so the classes match FER2013.

## Method

1. **Preprocessing**: parse pixel strings into arrays, one-hot encode labels, balance the classes with random oversampling (FER2013 is heavily imbalanced, e.g. very few *disgust* samples), and standardize the pixel values.
2. **Dimensionality reduction and visualization**: PCA (150 components, about 93% of the variance kept) followed by **t-SNE** to plot the data in 2D and inspect how the emotion classes cluster.
3. **PCA + SVM**: an RBF-kernel SVM on the PCA features, with `GridSearchCV` over `C` and `gamma` (best: `C=10`, `gamma=0.005`).
4. **CNN** (Keras): 5 convolutional layers (64→64→128→128→256 filters, 3×3), max pooling, dropout (0.2 to 0.5) to reduce overfitting, two 512-unit dense layers, and a softmax output. Trained with Adam and categorical cross-entropy.
5. **Evaluation**: classification reports (precision, recall, F1), confusion matrices, and accuracy/loss training curves.

We also tried transfer learning with a pre-trained **VGG16** (`test9.ipynb`). It did worse than our CNN (about 59%), likely because ImageNet features do not transfer well to tiny grayscale faces without more fine-tuning.

## Results

| Model | Dataset | Test accuracy (reported in notebooks) |
|---|---|---|
| CNN | FER2013 (full) | ~75% to 81% across runs |
| PCA + SVM | FER2013 | ~76% to 82% |
| CNN | CK+ | ~99% |

### Limitations (important)

Random oversampling was applied **before** the train/test split, so duplicated images can land in both the training and test sets. This **inflates** the numbers above. For reference, published state-of-the-art results on FER2013 are around 73% to 76%. A correct setup would split first and oversample only the training set. CK+ is small and posed, so near-perfect accuracy there is expected and does not generalize.

## Files

| File | Purpose |
|---|---|
| `cnn_test2024062802.ipynb` | Full pipeline: visualization, PCA + t-SNE, SVM, CNN |
| `test1.ipynb` to `test10.ipynb`, `cnn_test*.ipynb` | Experiments with different data fractions, dropout rates, and epochs |
| `test9.ipynb` | VGG16 transfer-learning experiment |
| `data_process.ipynb` | CK+ label cleaning |
| `guideline.txt` | Project plan and presentation outline |
| `ML-ppt*.pptx` | Presentation slides |

## Run Locally

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn tensorflow jupyter
unzip fer2013.csv.zip      # produces fer2013.csv
jupyter notebook cnn_test2024062802.ipynb
```

## Future Work

- Fix the oversampling leak and report clean test accuracy.
- Data augmentation (flips, small rotations) instead of duplicating samples.
- Real-time recognition from a webcam (OpenCV face detection + the trained CNN).
