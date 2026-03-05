# Importing required libraries
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import numpy as np
import pandas as pd
import random
import joblib

# Creating a synthetic dataset with intent patterns and sample user inputs
intent_patterns = {
    "greeting": [
        "hi", "hello", "hey", "good morning", "good evening",
        "hey there", "yo", "hello jarvis"
    ],
    "status": [
        "how are you", "are you fine", "how is it going",
        "how are you doing", "are you okay"
    ],
    "name": [
        "what is your name", "who are you",
        "tell me your name", "identify yourself"
    ],
    "goodbye": [
        "bye", "goodbye", "see you later",
        "talk to you later", "catch you later"
    ],
    "thanks": [
        "thank you", "thanks", "thanks a lot",
        "I appreciate it"
    ],
    "joke": [
        "tell me a joke", "make me laugh",
        "say something funny", "do you know a joke"
    ],
    "capabilities": [
        "what can you do", "how can you help me",
        "what are your features", "what services do you provide"
    ],
    "time": [
        "what time is it", "tell me the time",
        "current time please"
    ],
    "date": [
        "what is today's date", "tell me the date",
        "what day is today"
    ],
    "creator": [
        "who created you", "who made you",
        "who developed you"
    ],
    "origin": [
        "where are you from", "where do you live",
        "what is your origin"
    ],
    "system_control": [
        "shutdown system", "restart computer"
    ],
    "open_app": [
        "open google", "open youtube", "open chrome"
    ],
    "exit": [
        "exit", "quit", "close", "stop jarvis"
    ]
}

# Function to generate variations of input text for data augmentation

def generate_variation(text):
    variations = [
        text,
        text + " please",
        "jarvis " + text,
        text + " now",
        "can you " + text,
        "please " + text,
        text + " jarvis"
    ]
    return random.choice(variations)

data = []

# Expanding dataset: generate 40 samples per intent with variations
for intent, phrases in intent_patterns.items():
    for _ in range(40):  # 40 samples per intent
        phrase = random.choice(phrases)
        new_text = generate_variation(phrase)
        data.append((new_text, intent))

df_intent = pd.DataFrame(data, columns=["text", "intent"])

print("Total samples:", len(df_intent))


df_response = pd.DataFrame({
    "intent": [
        "greeting", "greeting",
        "status", "status",
        "name",
        "thanks", "thanks",
        "joke", "joke",
        "capabilities",
        "time",
        "date",
        "creator",
        "origin",
        "system_control",
        "open_app",
        "exit"
    ],
    "response": [
        "Hello Sir. How may I assist you?",
        "Greetings. I am JARVIS.",

        "All systems are functioning normally.",
        "Operating at peak efficiency.",

        "I am JARVIS, your AI assistant.",

        "Always at your service.",
        "Happy to help.",

        "Why do programmers prefer dark mode? Because light attracts bugs.",
        "I would tell you a UDP joke but you might not get it.",

        "I can assist with tasks, answer questions and automate processes.",

        "Real-time clock module not activated yet.",

        "Date module currently inactive.",

        "I was developed using Python and machine learning by huzafa lokhandwala.",

        "I reside within your system environment.",

        "System-level commands require administrator permissions.",

        "Application launch requires OS integration.",

        "ok bye see you later on"
    ]
})

# Preparing features (X) and labels (z)

z = df_intent["intent"]
x = df_intent["text"]

# Splitting dataset into training and testing sets
X_train, X_test, z_train, z_test = train_test_split(
    x, z, test_size=0.2, random_state=42
)
# Creating a pipeline with TF-IDF vectorizer and Logistic Regression model

p1 = Pipeline([
    ("scaler ",TfidfVectorizer()),
    ("model",LogisticRegression())
])
p1.fit(X_train,z_train)

# Interactive chatbot loop: predict intent and return a response

while True:
    user_input = input("enter your msg !")

    print("you : " , user_input)

    # Exit conditions for chatbot

    exit_st = np.array(["bye", "goodbye", "see you later","talk to you later", "catch you later",])

    if (user_input.lower() in exit_st):
        print("jarvis : ok shutting down, see you later  ")
        break

    # Predict intent and select a random response

    a = p1.predict([user_input])[0]
    responses = df_response[df_response["intent"] == a]["response"].values

    print("jarvis : " + random.choice(responses))

# Model evaluation on test set
ypred = p1.predict(X_test)

# Accuracy score
acc = accuracy_score(z_test,ypred)
print("accuracy of model is : ",round(acc,2))
print()

# Confusion matrix

con = confusion_matrix(z_test,ypred)
print("confusion matrix : ")
print()
print(con)
print()

# Classification report

cl = classification_report(z_test,ypred)
print("classification report : \n",cl)

# Save model

joblib.dump(p1, "jarvis_intent_model.pkl")
print("Model saved successfully!")