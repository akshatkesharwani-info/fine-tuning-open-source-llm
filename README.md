# Fine-Tuning an Open-Source LLM (Qwen2.5-0.5B + LoRA) for News Classification

A small open-source LLM (Qwen2.5-0.5B-Instruct) is fine-tuned with LoRA to sort news into World, Sports, Business, Technology, or "Other" when the text is not news about those topics. The same test function is used before and after training, so the comparison is fair.

> Data note: news articles are real (AG News: 2,000 train articles and a 200-article test sample). The "Other" class uses real movie reviews (Rotten Tomatoes) plus hand-written sentences and random letters.

## Problem (STAR)

- **Situation:** A small base LLM does not follow a fixed label list well. Before training it mostly answered "Business", and a 4-label classifier is forced to pick a topic even for text that is not news.
- **Task:** Make a small open-source model classify news correctly on a free Colab GPU, say "Other" for off-topic text, and measure all of it on unseen data.
- **Action:** Trained only a LoRA adapter (r=8) on 3,060 examples for 1 epoch. Scored the model by comparing the probabilities of the label words. Removed repeated test articles and checked that no test article was in the training data. Added an "Other" class and a "Not sure" confidence threshold. Found and fixed a length shortcut (see below).
- **Result:** Accuracy went from 39.5% to 85.0% on 200 unseen news articles. Short news (cut to 100 characters) went from 40.0% to 82.5%. 140 of 140 held-out off-topic texts were called "Other". Only 1.5 minutes of training, 0.22% of the weights trained, adapter size 4.2 MB, cost $0.

## Results (from the executed run file)

| Check | Before | After |
|---|---|---|
| News accuracy (200 unseen articles) | 39.5% | 85.0% |
| Short news accuracy (cut to 100 characters) | 40.0% | 82.5% |
| Off-topic texts called Other (140) | 10.7% | 100.0% |
| Real news wrongly called Other | 0 of 200 | 2 of 200 |
| Inference per sample | 33.8 ms | 37.7 ms |

### Per-class accuracy on news (%)

| Class | Samples | Before | After |
|---|---|---|---|
| World | 50 | 0.0 | 74.0 |
| Sports | 52 | 30.8 | 98.1 |
| Business | 54 | 100.0 | 87.0 |
| Technology | 44 | 20.5 | 79.5 |

The base model's 100% on Business and 0% on World show it was mostly answering "Business" for everything, so the 39.5% starting point is a model stuck on one label.

### Confusion table after fine-tuning (rows = true, columns = predicted)

| True | Business | Other | Sports | Technology | World |
|---|---|---|---|---|---|
| Business | 47 | 0 | 1 | 6 | 0 |
| Sports | 0 | 1 | 51 | 0 | 0 |
| Technology | 5 | 1 | 0 | 35 | 3 |
| World | 4 | 0 | 4 | 5 | 37 |

## The length shortcut I found and fixed

In my first fine-tuning run, the "Other" class used short texts and the news used long articles. The model learned that short text means "Other": short real sentences like "The team won the championship after a last minute goal." were all labelled Other with confidence 1.0. In the fixed version, 30% of the news training articles are cut short, and the Other texts are joined into different lengths. Average length is now similar (news test 240 characters, Other test 206). The same short sentences now come out as Sports (0.97), Business (0.96) and Technology (0.99).

## Fallbacks when the model does not know

| Layer | What it does | Result |
|---|---|---|
| Other class | Off-topic text gets the label "Other" | 140 of 140 held-out off-topic texts |
| Not sure | If the top probability is below 0.6, the answer is "Not sure" | 189 of 200 answered (94.5%), accuracy on answered 87.8% vs 85.0% overall, 11 sent to Not sure |

### Demo on new sentences (the last 4 are off-topic and were not in training)

| Text | Model answer | Confidence |
|---|---|---|
| The team won the championship after a last minute goal. | Sports | 0.97 |
| The bank raised its profit forecast for the year. | Business | 0.96 |
| A new chip from the company runs AI models faster. | Technology | 0.99 |
| Water the plants twice a week and keep them near a sunny window. | Technology (wrong) | 0.81 |
| My dog hates the rain but loves chasing the neighbour's cat. | Other | 0.90 |
| I had a strange dream about flying over the sea last night. | Other | 0.60 |
| qwxz plmk vbnt rrtu | Other | 1.00 |

## Project update checklist

| Item | Done in this project |
|---|---|
| Evaluation and accuracy | Same function before and after, per-class accuracy, confusion table, short-news test, off-topic test |
| Source citations | Not applicable, this is a classifier with no retrieved sources |
| Cost and latency tracking | Training time, peak GPU memory, adapter size, inference ms per sample, cost $0 |
| Fallbacks when the model does not know | "Other" class and the "Not sure" threshold |

## Training and cost

- Base model: Qwen/Qwen2.5-0.5B-Instruct (494 million parameters)
- Method: LoRA, r=8, alpha=16, on the attention layers. Trainable parameters: 1,081,344 (0.22%)
- Training examples: 3,060 (2,600 news including short copies, 460 Other), 382 steps, batch size 8, learning rate 2e-4
- Training time: 1.5 minutes on a free Colab T4. Peak GPU memory: 7.05 GB
- Loss went from about 8.7 at the start to about 0.1
- Adapter size: 4.2 MB. Cost: $0

## Things to know

- The 140 off-topic test texts are movie reviews and random letters, which are the same kinds of text the model saw in training for "Other". In the demo with 4 new off-topic sentences, 3 were handled and the gardening sentence was called Technology (0.81). The "Other" class is not a guarantee for every kind of off-topic text.
- 200 test articles is a small sample, so one article is half a percentage point.
- AG News has near-duplicate articles with the same headline and a slightly different body. Exact duplicates were removed (0 found), but one headline still appears twice in the generation demo.
- The `ag_news_lora/README.md` file inside the adapter folder is the model card that the PEFT library creates automatically.

## How to run

1. Open `fine_tuning_open_source_llm..ipynb` in Google Colab.
2. Turn on the GPU: Runtime > Change runtime type > T4 GPU.
3. Run all cells in order. No API key is needed. The first run downloads the model (about 1 GB) and the datasets.

## Files

- `fine_tuning_open_source_llm..ipynb` - executed notebook
- `training_loss.png` - training loss curve
- `before_after_accuracy.png` - per-class accuracy before vs after
- `ag_news_lora/` - saved LoRA adapter (4.2 MB)
- `requirements.txt` - libraries used

## Tech stack

Python, PyTorch, Hugging Face Transformers, PEFT (LoRA), datasets, pandas, matplotlib, Google Colab T4 GPU

## About me

Akshat Kesharwani - Data Analyst and Data Scientist (fresher)

- Portfolio: https://akshatkesharwani-info.github.io/
- GitHub: https://github.com/akshatkesharwani-info
