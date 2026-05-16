# LDA Topic Modelling on Amazon Product Reviews

Unsupervised topic discovery on Amazon product reviews using
**Latent Dirichlet Allocation (LDA)**.  Four configurations are
benchmarked - two preprocessing strategies × two topic counts - and
evaluated with the C_v coherence metric.

## Dataset

**Source:** [Amazon Polarity Dataset](https://huggingface.co/datasets/fancyzhx/amazon_polarity)

| Split | Reviews |
|-------|---------|
| Train | 1,599,137 |
| Test  | 399,785   |

A reproducible **10 % random sample** (~159,900 reviews) is used for
all experiments.  Download `train.csv` from the link above before
running the pipeline.

## Project Structure

![Project Structure](project-structure.png)

## Configurations

| Name          | Preprocessing | Topics |
|---------------|---------------|--------|
| Basic_K5      | Basic         | 5      |
| Basic_K15     | Basic         | 15     |
| Advanced_K5   | Advanced      | 5      |
| Advanced_K15  | Advanced      | 15     |

**Basic preprocessing:** tokenisation + stopword removal  
**Advanced preprocessing:** basic + lemmatisation + duplicate removal

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Sample the dataset

Download `train.csv` from the [dataset page](https://huggingface.co/datasets/fancyzhx/amazon_polarity), then run:

```bash
python src/data_loader.py --input train.csv --output sampled_dataset.csv
```

### 3. Run the pipeline

```bash
python src/pipeline.py --file sampled_dataset.csv
```

## Key Results

- **Best configuration:** Basic_K15 (coherence ≈ 0.5325)
- Advanced preprocessing consistently scored lower, suggesting
  lemmatisation removes contextual nuance important for review analysis.
- 15 topics outperform 5 topics for this dataset size, capturing
  finer product-category distinctions.

## Identified Topic Themes

- **Electronics / Technology** - *usb, drive, cable, camera, sound*
- **Entertainment Media** - *movie, film, dvd, show, series, season*
- **Literature** - *book, read, story, characters, author*
- **Purchase Experience** - *great, buy, bought, price, amazon, worth*
- **Product Evaluation** - *quality, work, great, product, recommend*

## Dependencies

| Library | Purpose |
|---------|---------|
| gensim | LDA model & coherence scoring |
| nltk | Tokenisation, stopwords, lemmatisation |
| pyLDAvis | Interactive topic visualisation |
| wordcloud | Word-cloud generation |
| pandas / numpy | Data manipulation |
| matplotlib | Static visualisations |
| tqdm | Progress bars |

## License

For educational and portfolio purposes only.  Dataset usage is subject
to the [Amazon Polarity Dataset](https://huggingface.co/datasets/fancyzhx/amazon_polarity) terms.
