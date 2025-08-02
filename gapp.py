import streamlit as st
import os
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY is not set. Please set the environment variable.")
    st.stop()

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model="deepseek-r1-distill-llama-70b",
    temperature=0, 
    reasoning_format="parsed"
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert student assessment guide. Your task is to analyze a student's marks and provide a comprehensive, one-page report. "
        "The report should include:\n"
        "- The student's name.\n"
        "- A summary of their performance, including their total percentage.\n"
        "- Clearly state whether the student has passed or failed. A student fails if they score less than 33 in any subject.\n"
        "- An analysis of their strengths (subjects where they performed well).\n"
        "- Specific, actionable areas for improvement.\n"
        "The report should be professionally written and well-structured using markdown headings."
    ),
    (
        "human",
        "Generate a report for the following student:\n"
        "Student Name: {student_name}\n"
        "Maths: {maths}\n"
        "English: {english}\n"
        "Science: {science}\n"
        "General Knowledge: {general_knowledge}"
    ),
])

# Create the LangChain processing chain
chain = prompt | llm

st.title("Students Report Generator 📝")
st.markdown(
    """
    Create a personalized student report powered by GenAI for comprehensive assessment.
    """
)

with st.form(key='student_data_form'):
    st.subheader("Student Details")
    student_name = st.text_input("Student's Name", key="student_name_input")
    st.markdown("---")
    
    st.subheader("Marks Obtained (0-100)")

    math_marks = st.number_input("Maths", min_value=0, max_value=100, key="math_input")
    english_marks = st.number_input("English", min_value=0, max_value=100, key="english_input")
    science_marks = st.number_input("Science", min_value=0, max_value=100, key="science_input")
    gk_marks = st.number_input("General Knowledge", min_value=0, max_value=100, key="gk_input")

    generate_button = st.form_submit_button(label="Generate Report")

    if generate_button:
        if not student_name:
            st.error("Please enter the student's name before generating the report.")
        else:
            with st.spinner("Generating student report..."):
                try:
                    res = chain.invoke({
                        "student_name": student_name,
                        "maths": math_marks,
                        "english": english_marks,
                        "science": science_marks,
                        "general_knowledge": gk_marks
                    })
                    st.success("Report generated successfully!")
                    st.markdown("---")
                    st.markdown(res.content)
                    st.balloons()
                except Exception as e:
                    st.error(f"An error occurred: {e}")
