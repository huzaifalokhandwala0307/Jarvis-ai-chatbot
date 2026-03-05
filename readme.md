# JARVIS AI Chatbot (Machine Learning Intent Classifier)

This project is a simple **AI chatbot named JARVIS** built using **Python and Machine Learning**. The chatbot uses **TF-IDF vectorization** and a **Logistic Regression model** to classify user input into predefined **intents** and respond accordingly. It runs in a **terminal-based interactive loop**, allowing users to type messages and receive intelligent responses from the system.

The chatbot works by first creating a **synthetic dataset of user intents** such as greetings, jokes, name queries, and system commands. Each intent contains multiple patterns (example phrases). The dataset is expanded using **data augmentation**, where different variations of phrases are generated (for example: adding "please", "jarvis", or "now"). This helps the model learn different ways a user might ask the same question.

The dataset is stored in a **Pandas DataFrame** containing two columns: the user text and the corresponding intent label. The data is then split into **training and testing sets** using Scikit-learn’s `train_test_split` function.

To convert text into numerical data suitable for machine learning, the project uses **TF-IDF (Term Frequency – Inverse Document Frequency)** through `TfidfVectorizer`. This transformation converts each sentence into a vector of numerical features representing word importance.

A **Scikit-learn Pipeline** is used to combine the TF-IDF vectorizer and the **Logistic Regression classifier** into a single workflow. The model is trained using the training dataset and later used to predict the intent of new user inputs.

During runtime, the chatbot continuously waits for user input through a **while loop**. When a message is entered, the model predicts its intent and selects a random response associated with that intent from a predefined response dataset. If the user enters exit commands such as "bye", "goodbye", or "see you later", the chatbot terminates the conversation.

After training and interaction, the model performance is evaluated using **Accuracy Score**, **Confusion Matrix**, and **Classification Report** to measure classification performance on the test dataset.

The chatbot currently supports several intents including greetings, status queries, name requests, jokes, thanks, capabilities, date and time questions, creator information, origin questions, system control commands, application launch commands, and exit instructions.

To run the project, install the required Python libraries:

pip install scikit-learn pandas numpy

Then execute the script:

python jarvis_chatbot.py

Example interaction:

enter your msg!
you : hello
jarvis : Hello Sir. How may I assist you?

enter your msg!
you : tell me a joke
jarvis : Why do programmers prefer dark mode? Because light attracts bugs.

enter your msg!
you : bye
jarvis : ok shutting down, see you later

Project structure:

jarvis-chatbot
│
├── jarvis_chatbot.py
├── README.md

Future improvements may include adding **speech recognition**, **text-to-speech responses**, integration with **system commands**, using **deep learning models like LSTM or Transformers**, connecting to external APIs (weather, time, etc.), and building a **GUI or web interface** for the chatbot.

Author: **Huzaifa Lokhandwala**
Developed using **Python, Machine Learning, and Scikit-learn**.
