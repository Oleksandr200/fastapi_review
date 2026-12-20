import json

import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

model_path = "sentiment_model.joblib"


class Trainer:

    # Model creation
    def train_and_save_model(self):

        with open("data.json", "r") as file:
            data = json.load(file)

        # Create a pipeline with a vectorizer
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


if __name__ == "__main__":
    model_trainer = Trainer()
    model_trainer.train_and_save_model()
