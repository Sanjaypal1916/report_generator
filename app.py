import streamlit as st
from langchain.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv('GROQ_API_KEY')

llm = ChatGroq(
    model="deepseek-r1-distill-llama-70b",
    temperature=0,
    max_tokens=None,
    reasoning_format="parsed",
    timeout=None,
    max_retries=2,
    # other params...
)


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a students accessment guide. You take the inputs as all subjects marks"
            "student_name: {name}"
            "maths : {maths}"
            "english: {english}"
            "Science : {science}"
            "general Knowledge : {general_knowledge}"
            "marks less then 33 is considered fail in any subject is considered fail"
            "Also Find the percentage total percentage"
            "and Draft a One-page students report with strengths and improvement areas."
            
        ),
    ]
)

chain = prompt | llm


st.title("Students Report Generator👋")
st.markdown(
    """ 
    Create Your own report Using GenAI for further assessment.
    """
)

student_name = st.text_input("Students Name")
math=st.number_input("Marks Obtained Maths")
english = st.number_input("Marks Obtained English")
science = st.number_input("Marks Obtained Science")
gk = st.number_input("Marks Obtained General-Knowledge")

if st.button("generate"):
    res = chain.invoke({
        "name" : student_name, 
        "maths": math, 
        "english": english, 
        "science": science, 
        "general_knowledge": gk
    })
    st.markdown(res.content)


if st.button("Send balloons!"):
    st.balloons()