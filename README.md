# RNN Sentiment Classifier

A sentiment classifier for Cornell movie reviews built with PyTorch. The project compares bidirectional stacked RNNs with self-attention against logistic regression and an MLP baseline.

## Dataset

The Cornell review dataset contains 2,000 movie reviews: 1,000 positive and 1,000 negative. Data is split using stratified sampling:

- 52.5% training: 1,050 reviews
- 17.5% development: 350 reviews
- 30% test: 600 reviews

## Approach

Reviews are preprocessed and tokenized for 300-dimensional Google News Word2Vec embeddings. Negations, punctuation, stopwords, hyphenated words, and ratings are handled during preprocessing.

The RNN model uses:

- Bidirectional and stacked GRU or LSTM cells
- Packed sequences to ignore padding
- A self-attention MLP to pool word outputs
- Cross-entropy loss and AdamW optimization

Hyperparameters tested include 1 or 2 RNN layers, 1 or 2 attention layers, and dropout values of 0.2, 0.4, and 0.8.

## Results

The best configuration was a one-layer bidirectional GRU with one attention layer and 0.4 dropout:

- Development accuracy: 87.43%
- Development macro-F1: 0.874
- Test macro-F1: 0.856
- LR and MLP test macro-F1: 0.867 and 0.868

The GRU performed well despite having fewer parameters than the best LSTM. Fine-tuning Word2Vec or learning random embeddings caused more overfitting on this relatively small training set.

## Files

- `Panagiota_christou_4th_exercise_in_RNNs.ipynb` - implementation and experiments
- `4th exercise_RNNs_Panagiota_Christou.pdf` - written report
- `data/review_polarity.tar.gz` - Cornell movie review dataset

## Usage

Open the notebook in Jupyter or Google Colab. Install the Python dependencies used in the notebook, then run the cells in order.
