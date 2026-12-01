# Pet Breed Classifier with Grad-CAM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abdelatifel/pet-breed-classifier/blob/main/notebooks/colab_run.ipynb)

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

> Not run yet. Training needs a GPU, and the Colab notebook does the whole thing in about 30 minutes on a free T4. I'll fill in this section with the real numbers once it's done.

The evaluation script produces:
- top-1 and top-5 accuracy on the 3,669 test images
- the 5 breeds the model gets wrong most often
- the breed pairs it mixes up most (`reports/metrics.json`)
- a confusion matrix (`reports/confusion_matrix.png`)
- Grad-CAM heatmaps for 4 correct and 4 wrong predictions (`reports/gradcam_examples.png`)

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
