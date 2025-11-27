# train_model.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
from preprocess import clean_text

df = pd.read_csv("cyber_resumes_500.csv")

# 1. Clean up data (important)
df = df.dropna()

df["text"] = df["text"].astype(str)
df["category"] = df["category"].astype(str)

df = df[df["text"].str.strip() != ""]
df = df[df["category"].str.strip() != ""]

# 2. Clean text
df["cleaned"] = df["text"].apply(clean_text)

# 3. Vectorize
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["cleaned"])
y = df["category"]

# 4. Train model
model = LogisticRegression(max_iter=2000)
model.fit(X, y)

# 5. Save model + vectorizer
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("🎉 Training successful!")
