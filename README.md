# Sentiment Analysis API

A small FastAPI service that classifies product reviews as **Positive** or
**Negative**. The application uses a scikit-learn `LogisticRegression` model
trained from simple keyword-based features.

## How it works

The model does not process the full meaning of a sentence. For each review it
calculates three numeric features:

- `num_words`: the number of words in the review;
- `num_positive_words`: the number of positive keywords found;
- `num_complaints`: the number of negative keywords found.

`model.py` trains the model from the built-in sample data and saves it to
`sentiment_model.joblib`. `main.py` loads that file when the FastAPI application
starts and uses it for predictions.

## Project structure

```text
.
├── main.py                  # FastAPI application and API endpoints
├── model.py                 # Feature creation, model training, and prediction
├── sentiment_model.joblib   # Serialized trained model
├── pyproject.toml           # Project metadata and dependencies
└── uv.lock                  # Locked dependency versions
```

## Requirements

- Python 3.14 or newer
- The dependencies listed in `pyproject.toml`

The project uses `uv` and includes a `uv.lock` file. Install `uv` if it is not
already available, then install the project dependencies:

```bash
uv sync
```

## Run the API

Start the application with:

```bash
uv run python main.py
```

The server listens on:

```text
http://localhost:8080
```

Interactive Swagger documentation is available at
[`http://localhost:8080/docs`](http://localhost:8080/docs).

## API endpoints

### `GET /health`

Checks whether the sentiment model was loaded successfully.

Example request:

```bash
curl http://localhost:8080/health
```

Example response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### `POST /predict`

Classifies a review. The `review` value is accepted as a query parameter.

Example request:

```bash
curl -X POST "http://localhost:8080/predict?review=I%20love%20this%20product"
```

Example response:

```json
{
  "review": "I love this product",
  "label": "Positive",
  "confidence": 0.85
}
```

If no `review` query parameter is supplied, the endpoint uses this default
review:

```text
I love this product, it's fantastic!
```

## Retrain the model

To recreate `sentiment_model.joblib` from the sample data, run:

```bash
uv run python model.py
```

The current training dataset contains only ten reviews, so this model is a
learning example and should not be treated as production-quality sentiment
analysis. For a real application, use a much larger labeled dataset, evaluate
the model on held-out data, and consider a text vectorizer or a pretrained
language model.

## Notes

- The model file must exist in the project root before the API starts.
- The API loads the model once during application startup.
- The prediction code performs case-insensitive keyword matching, but keyword
  matching is based on substrings rather than exact word boundaries.
