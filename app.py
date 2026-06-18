# ============================================================
# CodeAlpha Internship - Task 2: FAQ Chatbot
# Developer: [Your Name]
# Description: An intelligent FAQ chatbot for college queries
#              using NLP techniques and cosine similarity
# ============================================================

from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import string
import re
import os
from datetime import datetime

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Set template folder to work with both 'templates' and 'Templates'
template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'Templates'))
if not os.path.exists(template_dir):
    template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'templates'))

app = Flask(__name__, template_folder=template_dir)

faq_data = [
    {"question": "What are the admission requirements for undergraduate programs?", "answer": "For undergraduate admission, you need to have passed 10+2 (Class 12) with minimum 60% marks from a recognized board. You must submit your mark sheets, transfer certificate, character certificate, and passport-size photographs. Entrance exam scores (like JEE, NEET, or university-specific tests) may also be required depending on the course."},
    {"question": "How do I apply for admission to the college?", "answer": "You can apply for admission through our official college website or visit the admissions office directly. Fill out the online application form, upload required documents (mark sheets, ID proof, photos), pay the application fee online, and submit. You will receive a confirmation email with your application number."},
    {"question": "What is the fee structure for different courses?", "answer": "Fee structure varies by course. Engineering courses: Rs.80,000-Rs.1,20,000 per year. Science courses: Rs.40,000-Rs.60,000 per year. Arts & Commerce: Rs.25,000-Rs.40,000 per year. MBA/Management: Rs.1,00,000-Rs.1,50,000 per year. Fees include tuition, library, laboratory, and examination charges."},
    {"question": "What scholarships are available for students?", "answer": "We offer several scholarships: Merit Scholarship for students scoring above 85% (50% fee waiver), Government SC/ST/OBC scholarships, Sports Excellence Scholarship for state/national level athletes, Need-based Financial Aid for economically weaker sections, and Alumni Sponsored Scholarships."},
    {"question": "What are the hostel facilities available?", "answer": "The college provides separate hostels for boys and girls with 24/7 security. Facilities include furnished rooms (single/double/triple sharing), Wi-Fi connectivity, attached bathrooms, mess with 3 meals daily, laundry service, common room with TV, gym, indoor games, and medical room. Hostel fees range from Rs.60,000-Rs.90,000 per year including mess charges."},
    {"question": "What is the timing and schedule of college?", "answer": "College timings are Monday to Saturday from 9:00 AM to 5:00 PM. Morning session: 9:00 AM - 1:00 PM, Lunch break: 1:00 PM - 2:00 PM, Afternoon session: 2:00 PM - 5:00 PM. Library is open from 8:00 AM to 8:00 PM."},
    {"question": "How can I get my marksheet or certificate?", "answer": "Marksheets and certificates are issued by the examination department. Submit a written application with your enrollment number and ID proof. Original marksheets are available 45 days after result declaration. For duplicate copies, pay Rs.200 per document. Visit the exam section between 10 AM - 3 PM on weekdays."},
    {"question": "What sports and extracurricular activities are offered?", "answer": "We offer: Sports (Cricket, Football, Basketball, Volleyball, Badminton, Table Tennis, Chess, Athletics), Cultural Clubs (Music, Dance, Drama, Photography), Technical Clubs (Coding Club, Robotics, Science Club), NSS and NCC, Student Council, Debate and Quiz clubs."},
    {"question": "What is the library timing and how to borrow books?", "answer": "The central library is open Monday-Saturday 8:00 AM to 8:00 PM and Sunday 10:00 AM to 4:00 PM. Students can borrow up to 4 books for 14 days. Show your student ID card to borrow. Late return fine is Rs.2 per day per book. The library has 50,000+ books, e-journals, and digital resources."},
    {"question": "How does the college placement cell work?", "answer": "Our Training & Placement Cell actively connects students with top companies. In the final year, students are registered with the placement portal. Companies visit campus for recruitment drives. Average placement rate is 85%. Top recruiters include TCS, Infosys, Wipro, Amazon. Minimum package offered: Rs.3.5 LPA."},
    {"question": "What medical facilities are available on campus?", "answer": "The college has a fully equipped medical center with a resident doctor available Monday-Saturday 9 AM to 5 PM. Emergency medical help is available 24/7 through the hostel warden. First aid facilities are present in every building. Ambulance service is also available for emergencies."},
    {"question": "How do I get a student ID card?", "answer": "Student ID cards are issued during the first week of admission. Visit the student affairs office with your admission receipt and 2 passport-size photographs. For lost/damaged cards, apply for a duplicate by submitting a written application and paying Rs.100."},
    {"question": "What is the attendance requirement?", "answer": "Minimum 75% attendance is mandatory in each subject to be eligible for the semester examinations. Students with attendance below 75% will be detained. Medical leave requires a certificate from a registered doctor submitted within 3 days. Parents are notified via SMS for irregular attendance."},
    {"question": "How can I contact the college administration?", "answer": "You can contact the college administration through: Email: admin@college.edu | Phone: +91-XXXXXXXXXX | Walk-in: Administrative Block, Room 101, Monday-Friday 10 AM - 4 PM. For specific departments: Admissions: admissions@college.edu | Accounts: accounts@college.edu"},
    {"question": "What online learning resources does the college provide?", "answer": "The college provides access to: College LMS for course materials and assignments, NPTEL and Swayam courses, IEEE and Springer digital library access, Google Workspace for students, Microsoft Office 365 free for all students. Wi-Fi is available across the campus with 1 Gbps speed."},
]

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

questions = [item['question'] for item in faq_data]
preprocessed_questions = [preprocess_text(q) for q in questions]

vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words='english', max_features=5000)
tfidf_matrix = vectorizer.fit_transform(preprocessed_questions)

def find_best_answer(user_question, threshold=0.15):
    cleaned_question = preprocess_text(user_question)
    user_vector = vectorizer.transform([cleaned_question])
    similarities = cosine_similarity(user_vector, tfidf_matrix).flatten()
    best_match_idx = similarities.argmax()
    best_score = similarities[best_match_idx]

    if best_score >= threshold:
        return {'answer': faq_data[best_match_idx]['answer'], 'matched_question': faq_data[best_match_idx]['question'], 'confidence': round(float(best_score) * 100, 1), 'found': True}
    else:
        return {'answer': "I'm sorry, I couldn't find a relevant answer. Please contact admin@college.edu or visit the Admin Block between 10 AM - 4 PM.", 'matched_question': None, 'confidence': 0, 'found': False}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        if not user_message:
            return jsonify({'error': 'Empty message'}), 400
        result = find_best_answer(user_message)
        return jsonify({'answer': result['answer'], 'matched_question': result['matched_question'], 'confidence': result['confidence'], 'found': result['found'], 'timestamp': datetime.now().strftime('%I:%M %p')})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get_topics')
def get_topics():
    topics = [item['question'] for item in faq_data]
    return jsonify({'topics': topics})

if __name__ == '__main__':
    print("=" * 55)
    print("  College FAQ Chatbot - CodeAlpha Internship")
    print("  Open browser: http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=True)
