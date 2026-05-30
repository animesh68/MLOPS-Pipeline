import joblib

model = joblib.load("models/sentiment_model.pkl")

while True:
    text = input("Enter comment: ")

    prediction = model.predict([text])[0]

    if prediction == 1:
        print("Positive 😀")

    elif prediction == 0:
        print("Neutral 😐")

    else:
        print("Negative 😡")