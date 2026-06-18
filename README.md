# College FAQ Chatbot - CodeAlpha Internship

## Project Overview
An intelligent FAQ chatbot for college-related queries built using Python Flask and Natural Language Processing (NLP). The chatbot uses TF-IDF vectorization and cosine similarity to find the most relevant answers to student questions.

## Features
- Answers 15+ college-related FAQs
- NLP-powered question matching using TF-IDF and Cosine Similarity
- Real-time chat interface with typing indicator
- Quick topic sidebar for easy navigation
- Confidence score display for each response
- Responsive and modern UI design

## Technologies Used
- Python 3.x
- Flask (Web Framework)
- scikit-learn (TF-IDF Vectorizer, Cosine Similarity)
- NLTK (Natural Language Processing)
- HTML, CSS, JavaScript

## How It Works
1. FAQ questions are preprocessed using NLP techniques (lowercase, punctuation removal)
2. TF-IDF Vectorizer converts text into numerical vectors
3. When user asks a question, it is vectorized using the same model
4. Cosine similarity is calculated between user query and all FAQ questions
5. The FAQ with highest similarity score is returned as the answer

## How to Run
1. Install dependencies:
   ```
   pip install flask scikit-learn nltk
   ```
2. Run the application:
   ```
   python app.py
   ```
3. Open browser and go to: `http://127.0.0.1:5000`

## Project Structure
```
CodeAlpha_FAQChatbot/
├── app.py              # Main Flask application with NLP logic
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── templates/
    └── index.html      # Chat interface frontend
```
