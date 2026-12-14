import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


# Model creation
def train_and_save_model():
    data = {
        "review": [
            "I love this product, it's fantastic!",
            "Really satisfied with the quality!",
            "Terrible, I hate it.",
            "Not happy with the purchase.",
            "Absolutely amazing and wonderful!",
            "Worst experience ever.",
            "I am very pleased with my purchase.",
            "Disappointed, it didn't work as expected.",
            "The best thing I've ever bought.",
            "Totally awful, will not buy again.",
        ],
        "label": [1, 1, 0, 0, 1, 0, 1, 0, 1, 0],  # 1 = Positive, 0 = Negative
    }

    X = data["review"]
    y = data["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Convert the full review text into TF-IDF features, then classify it.
    model = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(ngram_range=(1, 2))),
            ("classifier", LogisticRegression(solver="lbfgs")),
        ]
    )
    model.fit(X_train, y_train)

    # Save model using joblib instead of pickle
    joblib.dump(model, "sentiment_model.joblib", compress=3)


# Define a callable class
class SentimentAnalyzer:
    def __init__(self, model_path):
        # Load the model using joblib
        self.model = joblib.load(model_path)

    def __call__(self, text):
        print(f"Analyzing text: {text}")

        # The pipeline vectorizes the complete review before predicting.
        prediction = self.model.predict([text])
        confidence_scores = self.model.predict_proba([text])
        print(f"Prediction: {prediction}, Confidence Scores: {confidence_scores}")

        class_index = list(self.model.classes_).index(prediction[0])
        result = {
            "label": "Positive" if prediction[0] == 1 else "Negative",
            "confidence": float(confidence_scores[0][class_index]),
        }
        return result


if __name__ == "__main__":
    train_and_save_model()
