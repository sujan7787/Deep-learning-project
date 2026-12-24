# SMS Spam Detection with PyTorch

A neural network that labels SMS messages as spam or ham (normal).

## How it works

1. Clean the text: lower case, remove URLs and stop words, stem the words
2. Turn it into numbers with TF-IDF
3. Train a PyTorch network (128 and 64 neurons, dropout 0.3)
4. Weight the loss, because spam is much rarer than ham
5. Keep the model with the best precision and stop early

## Result

Best spam precision: **0.94** on the test set. Precision matters most here, because a normal message marked as spam may never be read.

## Run

```bash
pip install jupyter torch scikit-learn nltk pandas
jupyter notebook DL_MODEL.ipynb
```

The dataset is not included in this repository.

## Known limitation

The best model was chosen using the test set, so the score may be slightly optimistic. A separate validation set would fix this.

## Author

Sujan Aryal · [GitHub](https://github.com/sujan7787)
