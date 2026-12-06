# Image Captioning with CLIP and GPT-2 (IE 7615 Generative Project, Group 2)

Neenu Santhosh and Srishti Rajpurohit, Northeastern University, Seattle

A model that looks at a photo and writes a short English caption for it. A frozen **CLIP ViT-B/32** encoder turns the image into a 512-number embedding, a small trained **mapping network** turns it into a prefix of 10 vectors, and **GPT-2** reads the prefix and writes the caption (prefix conditioning, based on ClipCap by Mokady et al., 2021).

## Dataset
**COCO Captions** (Karpathy split): 1,000 random images with about 5 human captions each, cleaned to **4,992 image-caption pairs** and split by image into **800 / 100 / 100** (train / validation / test).

## Repository contents
| File / folder | What it is |
|---|---|
| `IE 7615 Generative Project Proposal.pdf` | Project proposal |
| `Milestone1_Image_Captioning.ipynb` | Milestone 1: data cleaning, CLIP embeddings, GPT-2 tokens, retrieval baseline, 5 test runs |
| `Milestone2_Image_Captioning.ipynb` | Milestone 2: first trained model (prefix + fine-tuned GPT-2), greedy / beam / nucleus decoding |
| `IE 7615 Generative Project Milestone 2.pdf` | Milestone 2 report |
| `Milestone3_Image_Captioning.ipynb` | Milestone 3: retrieval baseline scores, 4 model variants, 7 decoding strategies, temperature and beam sweeps, all figures |
| `IE 7615 Generative Project Milestone 3.pdf` | Milestone 3 report |
| `figures/` | All plots from the Milestone 3 notebook |
| `IE 7615 Generative Project Final Report.pdf` | Final report (IEEE format) |
| `IE 7615 Generative Project Presentation.pdf` | Final presentation slides |
| `data/` | Data files from Milestone 1 |
| `requirements.txt` | Python packages |

## How to run
All notebooks run on **Google Colab with a T4 GPU**. Run them in this order:

1. **Milestone 1** downloads the COCO caption list and the 1,000 images (~40 MB) and saves `data/captions_clean.csv`, `data/clip_image_embeddings.pt` and `data/gpt2_tokens.pt`.
2. **Milestone 2** trains the first model (10 epochs, about 10 minutes) and generates captions with three decoding methods.
3. **Milestone 3** trains the four variants and runs the full evaluation (about 1 hour). It needs the three files saved by Milestone 1: zip the `data/` folder as `ie7615_data.zip` and upload it to the Colab Files panel before running. Result tables are saved as CSV files and figures as PNG files in `data/m3/`.

Packages: `torch`, `transformers`, `peft` (LoRA), `pycocoevalcap` (BLEU, ROUGE-L, CIDEr), `nltk` (METEOR), `pandas`, `numpy`, `matplotlib`, `pillow`, `requests`. Model checkpoints are not included (about 600 MB each).

## Main results (100 test images)
| Model | CIDEr (greedy) | CIDEr (beam k=3) | BLEU-4 (greedy) | CLIPScore (greedy) |
|---|---|---|---|---|
| retrieval baseline (Milestone 1) | 0.530 | - | 0.124 | 0.777* |
| prefix + full fine-tuning | 0.639 | 0.725 | 0.195 | 0.689 |
| **prefix + LoRA (best)** | **0.725** | **0.805** | **0.215** | **0.707** |
| prefix + frozen GPT-2 | 0.633 | 0.635 | 0.192 | 0.688 |
| cross-attention + full fine-tuning | 0.510 | 0.592 | 0.159 | 0.626 |
| human caption (reference) | 0.984 | - | 0.204 | 0.774 |

- Every trained model beats the retrieval baseline on CIDEr except cross-attention with greedy decoding.
- Prefix injection beats cross-attention on every metric.
- LoRA gives the best scores while training only 21% of the weights.
- All models overfit after 2 to 5 epochs because of the small dataset.
- Beam search is the most accurate decoding method; sampling is more varied but sometimes invents details.

\* The baseline picks captions with the same CLIP model that computes CLIPScore, so its CLIPScore is not a fair comparison.

## References
- Mokady, Hertz and Bermano. ClipCap: CLIP Prefix for Image Captioning. arXiv:2111.09734, 2021.
- Radford et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML, 2021.
- Radford et al. Language Models are Unsupervised Multitask Learners (GPT-2). OpenAI, 2019.
- Lin et al. Microsoft COCO: Common Objects in Context. ECCV, 2014.
- Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685, 2021.
