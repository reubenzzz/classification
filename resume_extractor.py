import re
import json
import os

# Sample Resume Text for Demonstration
SAMPLE_RESUME = """
ARJUN NAIR
Software Engineer & NLP Practitioner
Email: arjunnair.dev@gmail.com | Phone: +91 98765 43210
Website: github.com/arjunnair-dev | Location: Kerala, India

OBJECTIVE
Highly motivated Computer Science student at MBCCET with a strong interest in Machine Learning, Natural Language Processing, and Software Engineering. Experienced in building end-to-end data science pipelines and web services.

EDUCATION
Bachelor of Technology in Computer Science & Engineering
Mar Baselios Christian College of Engineering and Technology (MBCCET) - CGPA: 8.9/10 (Expected 2026)

SKILLS
- Programming: Python, Java, JavaScript, C++, SQL
- AI/NLP: Natural Language Processing, Sentiment Analysis, scikit-learn, NLTK, TextBlob, pandas, numpy
- Web Development: React.js, Node.js, Express, HTML5, CSS3, Flask
- Developer Tools: Git, GitHub, VS Code, Docker, Postman

EXPERIENCE
AI & NLP Project Developer
Mulearn MBCCET Campus Chapter | 2025 - Present
- Created a sentiment classifier from scratch using TF-IDF and Linear SVM on the IMDB dataset, yielding an 85.35% F1-score.
- Engineered dynamic text preprocessing algorithms, removing HTML tokens and lemmatizing text with NLTK.
- Built a programmatic Resume Extractor to parse raw unstructured text files into standardized JSON payloads.
"""

def extract_information(text):
    """
    Parses resume text using regex and dictionary matches to extract core metadata.
    """
    # 1. Extract Email Address
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    emails = re.findall(email_pattern, text)
    email = emails[0] if emails else "Not Found"
    
    # 2. Extract Phone Number
    phone_pattern = r'(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,5}\)?[-.\s]?\d{2,5}[-.\s]?\d{4,5}'
    phones = re.findall(phone_pattern, text)
    phone = phones[0] if phones else "Not Found"
    
    # 3. Extract Name (typically the first non-empty line of the resume)
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    name = lines[0] if lines else "Not Found"
    
    # 4. Extract Skills (lookup against standard tech keywords)
    skills_database = [
        'python', 'java', 'javascript', 'c++', 'sql', 'html5', 'css3', 'flask', 'react.js', 'node.js',
        'natural language processing', 'sentiment analysis', 'scikit-learn', 'nltk', 'textblob',
        'pandas', 'numpy', 'git', 'github', 'docker'
    ]
    
    found_skills = []
    text_lower = text.lower()
    for skill in skills_database:
        # Match using word boundaries to avoid substrings like 'c' matching 'c++'
        escaped_skill = re.escape(skill)
        # Handle special boundaries for symbols like ++ or .js
        if skill in ['c++', 'react.js', 'node.js']:
            pattern = rf'{escaped_skill}'
        else:
            pattern = rf'\b{escaped_skill}\b'
            
        if re.search(pattern, text_lower):
            # Capitalize nicely
            if skill in ['c++', 'sql', 'nltk', 'html5', 'css3', 'git', 'github', 'vs code', 'ai']:
                found_skills.append(skill.upper())
            elif skill in ['react.js', 'node.js', 'scikit-learn']:
                found_skills.append(skill)
            else:
                found_skills.append(skill.title())
                
    # 5. Extract Education details
    education_keywords = ['bachelor', 'b.tech', 'master', 'phd', 'degree', 'school', 'college', 'mbccet']
    education = []
    for line in text.split('\n'):
        if any(keyword in line.lower() for keyword in education_keywords):
            cleaned_line = re.sub(r'\s+', ' ', line).strip()
            if len(cleaned_line) > 10 and cleaned_line not in education:
                education.append(cleaned_line)
                
    return {
        "name": name,
        "email": email,
        "phone": phone,
        "skills": found_skills,
        "education": education[:2]
    }

def main():
    print("Reading and parsing resume text...")
    extracted_data = extract_information(SAMPLE_RESUME)
    
    # Print to standard output
    print("\n" + "="*40)
    print("          EXTRACTED PROFILE")
    print("="*40)
    print(f"Name:      {extracted_data['name']}")
    print(f"Email:     {extracted_data['email']}")
    print(f"Phone:     {extracted_data['phone']}")
    print(f"Skills:    {', '.join(extracted_data['skills'])}")
    print(f"Education: {extracted_data['education'][0]}")
    print("="*40)
    
    # Save to output.json
    output_file = "output.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(extracted_data, f, indent=4)
        
    print(f"\nResume parsed and saved successfully to: {os.path.abspath(output_file)}")

if __name__ == "__main__":
    main()
