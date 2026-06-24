import pandas as pd
import re
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report


print("Loading dataset...")

# reading dataset
df = pd.read_csv("data/IMDB Dataset.csv")

# print(df.head())
# print(df.shape)

if df.empty:
    print("Dataset not loaded properly")
else:
    print("Dataset loaded successfully")

print("\nDataset Shape :", df.shape)


# basic cleaning for now
# may add stopwords later
def clean_text(text):

    # remove html tags
    text = re.sub(r"<.*?>", "", text)

    # remove symbols
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # lowercase
    text = text.lower()

    return text


print("\nCleaning reviews...")

df["clean_review"] = df["review"].apply(clean_text)

# print(df["clean_review"][0])


print("\nCreating TF-IDF features...")

# tried 3000 before
# tfidf = TfidfVectorizer(max_features=3000)

# currently using 5000
tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(df["clean_review"])

y = df["sentiment"]

print("Feature matrix shape :", X.shape)


print("\nSplitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training shape :", X_train.shape)
print("Testing shape :", X_test.shape)


# model = LogisticRegression(max_iter=500)

print("\nTraining model...")

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Training completed")


# prediction on test set
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy :", round(accuracy * 100, 2), "%")

if accuracy >= 0.90:
    print("Accuracy is very good")

elif accuracy >= 0.80:
    print("Accuracy is decent")

else:
    print("Need to improve model")


print("\nClassification Report\n")

print(classification_report(y_test, y_pred))


print("Saving model...")

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("Model saved successfully")


print("\n------ User Review Prediction ------")

user_review = input("Enter a movie review : ")

if len(user_review) == 0:

    print("Empty input")

else:

    cleaned_review = clean_text(user_review)

    review_vector = tfidf.transform([cleaned_review])

    prediction = model.predict(review_vector)

    print("\nPredicted Sentiment :", prediction[0])

    aspect_keywords = {

        "Story": [
            "story", "plot", "script", "writing",
            "screenplay", "narrative", "twist"
        ],

        "Acting": [
            "acting", "actor", "actors",
            "actress", "cast", "performance"
        ],

        "Characters": [
            "character", "characters",
            "protagonist", "villain",
            "hero", "heroine"
        ],

        "Direction": [
            "direction", "director",
            "directed", "filmmaking"
        ],

        "Music": [
            "music", "song", "songs",
            "soundtrack", "bgm",
            "background score"
        ],

        "Visuals": [
            "visual", "visuals",
            "cinematography", "camera",
            "vfx", "effects", "cgi"
        ],

        "Pacing": [
            "pace", "pacing",
            "slow", "fast",
            "drag", "dragging"
        ],

        "Comedy": [
            "comedy", "funny",
            "humor", "jokes"
        ],

        "Action": [
            "action", "fight",
            "fight scenes", "stunts",
            "battle"
        ],

        "Dialogue": [
            "dialogue", "dialogs",
            "lines", "quotes"
        ],

        "Ending": [
            "ending", "finale",
            "climax", "conclusion"
        ],

        "Emotion": [
            "emotional", "emotion",
            "heartbreaking", "touching"
        ],

        "Romance": [
            "romance", "romantic",
            "love story"
        ],

        "Thrill": [
            "thriller", "thrill",
            "suspense", "mystery"
        ]
    }

    # finding aspects mentioned in review
    found_aspects = []

    for aspect, words in aspect_keywords.items():

        for word in words:

            if word in cleaned_review:

                found_aspects.append(aspect)

                break

    # overall response
    if prediction[0] == "positive":

        print("People seem to like this movie.")

    else:

        print("People seem to dislike this movie.")

    # aspect output
    if len(found_aspects) == 0:

        print("Specific aspects : Overall movie")

    else:

        print("Specific aspects :", ", ".join(found_aspects))

