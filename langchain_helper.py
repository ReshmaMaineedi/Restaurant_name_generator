# langchain_helper.py


from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SimpleSequentialChain

import os
from dotenv import load_dotenv

# Load the .env file
load_dotenv()

# Now it’s available as an environment variable
openai_key = os.getenv("OPENAI_API_KEY")



llm = ChatOpenAI(model="gpt-4o", temperature=0.7)

# Prompt for restaurant name
prompt_name = PromptTemplate(
    input_variables=["cuisine"],
    template="Suggest a fancy and unique restaurant name for {cuisine} food."
)
name_chain = LLMChain(llm=llm, prompt=prompt_name)
# Prompt for menu items
prompt_menu= PromptTemplate(
    input_variables=["restaurant_name"],
    template="Suggest 5 popular menu items for the restaurant named {restaurant_name}, comma separated."
)
menu_chain = LLMChain(llm=llm, prompt=prompt_menu)
# .strip() is a string method in Python.
#It removes any leading and trailing whitespace (spaces, tabs, newlines) from a string.

# 5. Combine into a single function for Streamlit
def generate_restaurant_name_and_items(cuisine):
    restaurant_name = name_chain.run(cuisine).strip()
    menu_items = menu_chain.run(restaurant_name).strip()
    return {
        "restaurant_name": restaurant_name,
        "menu_items": menu_items
    }
