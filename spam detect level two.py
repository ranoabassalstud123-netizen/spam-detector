import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score ,classification_report

import pickle


df = pd.read_csv(
    "D:\\Ai Plan\\sms+spam+collection\\SMSSpamCollection",
    sep='\t',
    names=["label", "text"],
    encoding='latin-1'
)

df.columns=['label','text']

df['label']=df['label'].map({'spam':1,'ham':0})

def clean_text(text):
    text=text.lower()
    text=re.sub(r'[^a-zA-Z]',' ',text)
    return text

df['text']=df['text'].apply(clean_text)

X_train,X_test,y_train,y_test=train_test_split(df['text'],df['label'],test_size=0.2)
vectorizer=TfidfVectorizer(
    stop_words='english',
    ngram_range=(1,2),
    max_df=0.8
)
X_train_vec=vectorizer.fit_transform(X_train)
X_test_vec=vectorizer.transform(X_test)

model=LogisticRegression(max_iter=1000)
model.fit(X_train_vec,y_train)

pred=model.predict(X_test_vec)
print("Acccuracy:",accuracy_score(y_test,pred))
print("\nReport:\n",classification_report)
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅mode saved")

