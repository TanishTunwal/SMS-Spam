import streamlit as st
import pickle


# Load the vectorizer and model
@st.cache_resource
def load_model():
    with open('vectorize.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    return vectorizer, model


# Main app
st.title("📧 Spam Message Detector")
st.write("Enter a message to check if it's spam or not")

# Load model and vectorizer
try:
    vectorizer, model = load_model()

    # Text input
    message = st.text_area("Enter your message:", height=150)

    # Predict button
    if st.button("Check Message"):
        if message.strip():
            # Transform the message
            message_vectorized = vectorizer.transform([message])

            # Make prediction
            prediction = model.predict(message_vectorized)[0]

            # Display result
            if prediction == 1:
                st.error("🚨 **SPAM**")
            else:
                st.success("✅ **NOT SPAM**")
        else:
            st.warning("Please enter a message first!")

except FileNotFoundError as e:
    st.error(
        "⚠️ Model files not found. Please ensure 'vectorizer.pkl' and 'model.pkl' are in the same directory as this app.")
except Exception as e:
    st.error(f"An error occurred: {str(e)}")
