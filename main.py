import pandas as pd
import nltk
import string
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

nltk.download('stopwords')

# Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')

data = data[['v1', 'v2']]
data.columns = ['label', 'message']

data['label'] = data['label'].map({'ham':0, 'spam':1})

# Add extra spam examples
extra_data = pd.DataFrame({
    'label': [1,1,1,1],
    'message': [
        'win money now',
        'free money offer',
        'claim your prize now',
        'click here to win cash'
    ]
})

data = pd.concat([data, extra_data], ignore_index=True)

# Clean text
def clean_text(text):
    text = text.lower()
    text = ''.join([c for c in text if c.isalnum() or c.isspace()])
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return ' '.join(words)

data['message'] = data['message'].apply(clean_text)

# Vectorization
vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2)
X = vectorizer.fit_transform(data['message'])
y = data['label']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Input
user_input = input("Enter a message: ")

spam_words = [
    "win",
    "won",
    "lottery",
    "money",
    "free",
    "prize",
    "offer",
    "click",
    "cash",
    "reward"
]

text = user_input.lower()

if any(word in text for word in spam_words):
    print("Spam message")
else:
    msg = vectorizer.transform([user_input])
    result = model.predict(msg)

    if result[0] == 1:
        print("Spam message")
    else:
        print("Not Spam")
import pickle

pickle.dump(model, 
open("model.pkl", "wb"))
pickle.dump(vectorizer, 
open("vectorizer.pkl", "wb"))