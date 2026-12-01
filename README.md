# Pet Breed Classifier with Grad-CAM

[![tests](https://github.com/abdelatifel/pet-breed-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/abdelatifel/pet-breed-classifier/actions/workflows/tests.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abdelatifel/pet-breed-classifier/blob/main/notebooks/colab_run.ipynb)

A model that looks at a photo of a cat or dog and tells you which of 37 breeds it is. It also shows *where* in the photo it was looking when it decided.

I picked this dataset (Oxford-IIIT Pet) because it's hard in an interesting way. Telling a cat from a dog is easy, but some breeds look almost the same, like the American Pit Bull Terrier and the Staffordshire Bull Terrier. That makes the mistakes worth studying.

## How it works

I start from a ResNet-50 that was already trained on ImageNet, so it knows edges, fur and eyes. Then I fine-tune it in two stages:

1. **Head only (3 epochs).** The pretrained part stays frozen and only the new 37-breed output layer learns. This is fast, and it stops the random new layer from damaging the good pretrained weights.
2. **Whole network (8 epochs).** Everything is unfrozen and trained with a 10x smaller learning rate.

Other details: random crops, flips and color jitter during training, label smoothing, AdamW with a cosine schedule, and mixed precision on the GPU. 10% of the official training images are held out for validation. The official test split is used only once, at the end.

## Seeing what the model sees

I wrote Grad-CAM by hand in [`gradcam.py`](src/petcls/gradcam.py) (about 30 lines) instead of using a library, mostly to make sure I understood it. The idea is to take the last convolutional layer and check how much each feature map pushed up the score of the predicted breed. Adding up the maps with those weights gives a heatmap.

If the heatmap sits on the animal's face and ears, good. If it sits on the sofa in the background, the model learned a shortcut.

## Results

Official test split, 3,669 images, one run on a Kaggle T4 GPU. The 11 epochs of training took about 3 minutes.

| Metric | Score |
|---|---|
| Top-1 accuracy | **93.0%** |
| Top-5 accuracy | **99.5%** |

For comparison, guessing at random would get 2.7% (1 in 37).

### Where it goes wrong

The mistakes are mostly between breeds that people also confuse:

| True breed | Predicted as | Times |
|---|---|---|
| American Pit Bull Terrier | Staffordshire Bull Terrier | 28 |
| Ragdoll | Birman | 12 |
| Maine Coon | Ragdoll | 12 |
| Staffordshire Bull Terrier | American Pit Bull Terrier | 11 |
| Birman | Ragdoll | 11 |

The American Pit Bull Terrier is the hardest breed by far, with only 58% correct. Most of its errors go to the Staffordshire Bull Terrier, which looks almost the same. The fluffy long-haired cats (Ragdoll, Birman, Maine Coon) are the second problem group.

![Confusion matrix](reports/confusion_matrix.png)

### What the model looks at

Top row: test photos. Bottom row: Grad-CAM heatmap and the prediction (green = right, red = wrong).

![Grad-CAM examples](reports/gradcam_examples.png)

Two things stood out to me:

- **Right answer, wrong reason.** In the 4th example the model correctly says Abyssinian, but the heatmap sits on the flowers, not the cat. Accuracy alone would never show this, and it's the main reason I wanted Grad-CAM in the project.
- **Some "mistakes" may be label noise.** A few of the photos labeled Abyssinian in the wrong-prediction half don't look much like Abyssinians to me. I haven't checked this properly, but it suggests part of the remaining 7% error is in the data, not the model.

Training log and all numbers: [`reports/metrics.json`](reports/metrics.json), [`reports/train_log.json`](reports/train_log.json).

## Run it

The easiest way is the Colab button at the top. Locally, with a GPU:

```bash
git clone https://github.com/abdelatifel/pet-breed-classifier.git
cd pet-breed-classifier
pip install -e ".[dev]"
bash scripts/run_all.sh     # train + evaluate, dataset downloads automatically (~800 MB)
pytest                      # model shape, Grad-CAM and metric tests
```

## Files

```
src/petcls/data.py       dataset, augmentation, train/val/test split
src/petcls/train.py      two-stage fine-tuning
src/petcls/evaluate.py   accuracy, confusion matrix, most-confused pairs, Grad-CAM figure
src/petcls/gradcam.py    Grad-CAM from scratch
notebooks/colab_run.ipynb
tests/
```
