import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

model_path = "sentiment_model.joblib"


# Define a callable class
class SentimentAnalyzer:
    def __init__(self):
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

    # Model creation
    def train_and_save_model(self):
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
                "The quality exceeded my expectations.",
                "Excellent product and fast delivery.",
                "It works perfectly and feels well made.",
                "I would happily recommend this to friends.",
                "The design is beautiful and practical.",
                "Great value for the price.",
                "Customer support was helpful and friendly.",
                "This purchase made my life much easier.",
                "The product arrived on time and in perfect condition.",
                "I am impressed by how reliable it is.",
                "The instructions were clear and easy to follow.",
                "It is comfortable, durable, and exactly as described.",
                "A wonderful purchase that I use every day.",
                "The service was smooth from start to finish.",
                "I am delighted with this product.",
                "The results were better than I hoped for.",
                "This is a dependable product with excellent performance.",
                "Everything about the purchase was easy and pleasant.",
                "The product feels premium and lasts a long time.",
                "I am very satisfied and would buy it again.",
                "The product broke after only one use.",
                "Very poor quality and a complete waste of money.",
                "The delivery was late and the package was damaged.",
                "I regret buying this product.",
                "It does not work as advertised.",
                "The material feels cheap and flimsy.",
                "Customer service ignored my complaint.",
                "The instructions were confusing and incomplete.",
                "This was the most disappointing purchase I have made.",
                "The product is uncomfortable and poorly designed.",
                "I received the wrong item.",
                "It stopped working after a few days.",
                "The quality is much worse than I expected.",
                "The order arrived missing important parts.",
                "I would not recommend this product to anyone.",
                "The price is far too high for such poor performance.",
                "The return process was frustrating and slow.",
                "This product caused more problems than it solved.",
                "The packaging was damaged and the item was scratched.",
                "I am unhappy with this purchase.",
            ],
            "label": [
                1,
                1,
                0,
                0,
                1,
                0,
                1,
                0,
                1,
                0,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],  # 1 = Positive, 0 = Negative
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


if __name__ == "__main__":
    model_trainer = SentimentAnalyzer()
    model_trainer.train_and_save_model()
