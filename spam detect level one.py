import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

data = {
    "text":[ 
        "Win money now",
        "Hello how are you",
        "Free prize available",
        "Let's meet tomorrow",
        "Congratulations you won",
        "Are you coming tonight"
    ],
    "label":[1,0,1,0,1,0]
          
}

df=pd.DataFrame(data)

X_train,X_test,y_train,y_test = train_test_split(df["text"],df["label"],train_size=0.3)

vectorizer=CountVectorizer()
X_train_vec=vectorizer.fit_transform(X_train)
X_test_vec=vectorizer.transform(X_test)


model=MultinomialNB()
model.fit(X_train_vec,y_train)

predictions=model.predict(X_test_vec)

print("accuracy:",accuracy_score(y_test,predictions))

msg=["Free money offer"]
msg_vec= vectorizer.transform(msg)
print("predicyion:",model.predict(msg_vec))


 
