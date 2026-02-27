import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')

# If your dataset has different column names, this handles common formats
if 'v1' in data.columns:
    data = data[['v1', 'v2']]
    data.columns = ['label', 'message']
elif 'label' in data.columns:
    data = data[['label', 'text']]
    data.columns = ['label', 'message']

# Convert labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Split
X_train, X_test, y_train, y_test = train_test_split(
    data['message'], data['label'], test_size=0.2, random_state=42
)

# Vectorization
vectorizer = CountVectorizer()
X_train_transformed = vectorizer.fit_transform(X_train)

# Train model
model = MultinomialNB()
model.fit(X_train_transformed, y_train)

# Accuracy
accuracy = model.score(vectorizer.transform(X_test), y_test)
print("Model Accuracy:", accuracy)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained and saved successfully!")