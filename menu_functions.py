import time
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from datetime import datetime
import functools
import torch
import requests

from transformers import AutoModelForTokenClassification, pipeline, AutoTokenizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from langchain.schema import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from google.cloud import translate_v2 as translate

# API keys are read from a .env file (see .env.example)
load_dotenv()

def HF_model(model, question):
    """
    Load a specific Hugging Face model for Named Entity Recognition (NER) 
    and extract named entities from the input text

    Args:
        model (str): The type of model to use ("hours" or "loc")
        question (str): The text input to analyze for named entities

    Returns:
        list: A list of named entities with their details (e.g., entity type, word)
    """
    if model == "hours":
        m = AutoModelForTokenClassification.from_pretrained("DAMO-NLP-SG/roberta-time_identification")
        tokenizer = AutoTokenizer.from_pretrained("DAMO-NLP-SG/roberta-time_identification")
        nlp = pipeline("ner", model=m, tokenizer=tokenizer, aggregation_strategy="simple")
        ner_results = nlp(question)
    if model == "loc":
        m = AutoModelForTokenClassification.from_pretrained("Babelscape/wikineural-multilingual-ner")
        tokenizer = AutoTokenizer.from_pretrained("Babelscape/wikineural-multilingual-ner")
        nlp = pipeline("ner", model=m, tokenizer=tokenizer, aggregation_strategy="simple")
        ner_results = nlp(question)
    
    return ner_results

def resto_link(resto):
    """
    Match restaurant names against a predefined list using cosine similarity 
    and generate their corresponding URLs

    Args:
        resto (list): A list of restaurant names

    Returns:
        list: A list of URLs corresponding to the input restaurant names
    """
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    vec_resto = ["cafeteria le pege", "resto u gallia", "resto u esplanade", "resto u paul appell", "le 32", "lannexe", 
                 "resto u illkirch", "cafeteria mini r", "resto u cronenbourg", "le cristal shop ru esplanade"]
    link = []
    for i in range(len(resto)):
        sim_score = []
        for j in range(len(vec_resto)):
            embeddings1 = model.encode([resto[i]], convert_to_tensor=True)
            embeddings2 = model.encode([vec_resto[j]], convert_to_tensor=True)
            sim_score.append(torch.nn.functional.cosine_similarity(embeddings1, embeddings2).item())
        if max(sim_score) < 0.5:
            link.append("Error")
        else:
            k = sim_score.index(max(sim_score))
            if vec_resto[k] == "resto u paul appell":
                link.append("https://www.crous-strasbourg.fr/restaurant/" + vec_resto[k].replace(" ", "-") + "/")
            else:
                link.append("https://www.crous-strasbourg.fr/restaurant/" + vec_resto[k].replace(" ", "-") + "-2/")
    
    return link

def get_link(question):
    """
    Extract restaurant-related entities from a question and generate corresponding links

    Args:
        question (str): User's query related to restaurants

    Returns:
        tuple: A tuple containing:
            - list: Generated links for the restaurants
            - list: Names of the detected restaurants
    """
    restaurants_name = []
    ent = HF_model("loc", question)
    for i in range(len(ent)):
        entity_group = ent[i]['entity_group']
        if entity_group == "ORG" or entity_group == "LOC":
            restaurants_name.append(ent[i]['word'])
    if restaurants_name == []:
        restaurants_name = ["pege", "gallia", "esplanade", "paul appell", "32", "lannexe", 
                 "illkirch", "cronenbourg", "cristal shop"]
    link = resto_link(restaurants_name)
    return link, restaurants_name

def get_hours_meal(question):
    """
    Determine the meal type (lunch or dinner) based on the question or current time

    Args:
        question (str): User's question

    Returns:
        str: "lunch" or "diner" based on the context or time
    """
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    repas = ["diner", "lunch"]
    word = question.split(" ")
    sim_score = []
    r = []
    for i in range(len(question.split(" "))):
        for j in range(len(repas)):
            embeddings1 = model.encode([word[i]], convert_to_tensor=True)
            embeddings2 = model.encode([repas[j]], convert_to_tensor=True)
            sim_score.append(torch.nn.functional.cosine_similarity(embeddings1, embeddings2).item())
            r.append(repas[j])
    max_ = max(sim_score)
    if max_ < 0.6:
        current_time = datetime.now().strftime('%H:%M:%S')
        if '14:00:00' < current_time and '21:00:00' > current_time:
            r_ = "diner"
        else:
            r_ = "lunch"
    else:
        r_ = r[sim_score.index(max(sim_score))]
    
    return r_

def get_day(question):
    """
    Extract the day mentioned in the question or return 'today' by default

    Args:
        question (str): User's question

    Returns:
        str: The extracted day (e.g., 'today') or a specific date
    """
    t = HF_model("hours", question)
    if t == []:
        day = 'today'
    else:
        day = t[0]["word"].replace(" ", "")
    return day

@functools.cache
def page(urlpage): 
    """
    Retrieves the HTML content of a webpage using BeautifulSoup.

    Args:
        urlpage (str): The URL of the webpage to scrape.

    Returns:
        BeautifulSoup: Parsed HTML content of the webpage.
    """
    user_agent = {'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:122.0) Gecko/20100101 Firefox/122.0'}
    time.sleep(0 + np.random.rand()/5)
    res = requests.get(urlpage, headers = user_agent)
    soup = BeautifulSoup(res.text, 'html.parser')
    return soup

def format_menu(foodies, header):
    """
    Turns the HTML list of dishes of one meal into text.

    Args:
        foodies (Tag): The <ul> element containing the dishes.
        header (str): Text placed before the dishes (date, restaurant and meal).

    Returns:
        str: The formatted menu.
    """
    menu = header + " \n\n"
    for li in foodies.find_all("li"):
        sub_list = li.find("ul")
        if sub_list is not None:
            # Section title followed by its own list of dishes
            title = li.text.replace(sub_list.text, "").strip()
            if title:
                menu += "\n" + title + "\n\n"
        elif li.text.strip() not in ("", "-"):
            menu += "- " + li.text.strip() + "\n"

    # Remove the text on the origin of the meat
    origine_index = menu.lower().find("origine")
    if origine_index != -1:
        menu = menu[:origine_index].strip()
    return menu

def get_menu_bs_unique_all_day(links, restaurants_name, meal, only_today=False):
    """
    Scrapes the menus published by a list of restaurants.

    Args:
        links (list): List of URLs corresponding to the restaurants.
        restaurants_name (list): List of restaurant names.
        meal (str): The meal type ("lunch" or "diner").
        only_today (bool): If True, keep only today's menu.

    Returns:
        list: A list of formatted menu strings.
    """
    all_menus = []
    today = datetime.now().strftime("%Y-%m-%d")

    for link, name in zip(links, restaurants_name):
        soup = page(link) # Fetch the HTML content of the restaurant page
        found = False

        # Each "menu" block is one day, each "meal" block is lunch or dinner
        for day in soup.find_all("div", class_="menu"):
            date = day.find("time")
            if date is None or (only_today and date.get("datetime") != today):
                continue
            for block in day.find_all("div", class_="meal"):
                title = block.find(class_="meal_title")
                foodies = block.find("ul", class_="meal_foodies")
                if title is None or foodies is None:
                    continue
                meal_ = "lunch" if title.text.strip() == "Déjeuner" else "diner"
                if meal_ == meal:
                    all_menus.append(format_menu(foodies, f"{date.text.strip()} à {name} pour le {meal}"))
                    found = True

        if not found:
            all_menus.append(f"Menu du {today} à {name} pour le {meal} \n\n menu not available")

    return all_menus

def get_menu_bs_unique_today(links, restaurants_name, meal):
    """
    Scrapes today's menu for a list of restaurants (see get_menu_bs_unique_all_day).
    """
    return get_menu_bs_unique_all_day(links, restaurants_name, meal, only_today=True)

def add_allergens(menu, similarity_threshold=0.5):
    """
    Adds allergens to dishes in a given menu and includes a summary of allergens at the end of each menu.

    Args:
        menu (str): String containing the menu items
        similarity_threshold (float): Similarity threshold to consider a dish similar

    Returns:
        str: Menu modified with allergens summary appended after each menu section
    """
    # Load model and data
    model = SentenceTransformer('all-MiniLM-L6-v2')
    df = pd.read_csv("data/recipe_allergens.csv")
    recipe_names = df['Recipes (French)'].tolist()

    # Calculate embeddings of recipes
    recipe_embeddings = model.encode(recipe_names)

    def find_allergens(dishe):
        """
        Finds the allergens associated with a given dish by comparing it to a dataset of recipes.
    
        Args:
            dishe (str): The name of the dish to analyze.
    
        Returns:
            str: A comma-separated string of allergens present in the dish.
                 Returns None if no similar dish is found above the similarity threshold.
        """
        
        # Find the most similar dish
        embeddings = model.encode([dishe])
        similarity_scores = cosine_similarity(embeddings, recipe_embeddings)[0]
        most_similar_index = similarity_scores.argmax()
        max_similarity_score = similarity_scores[most_similar_index]

        if max_similarity_score < similarity_threshold:
            return None

        # Recover allergens from similar dishes
        most_similar_recipe = df.iloc[most_similar_index]
        allergies = {
            "Gluten": most_similar_recipe['Gluten'], "Shellfish": most_similar_recipe['Shellfish'],
            "Eggs": most_similar_recipe['Eggs'],
            "Peanut": most_similar_recipe['Peanut'], "Lactose": most_similar_recipe['Lactose'],
            "Soy": most_similar_recipe['Soy'], "Nut": most_similar_recipe['Nut'],
            "Celery": most_similar_recipe['Celery'], "Mustard": most_similar_recipe['Mustard'],
            "Sesame": most_similar_recipe['Sesame'], "Lupins": most_similar_recipe['Lupins'],
            "Molluscs": most_similar_recipe['Molluscs']
        }
        return ", ".join([k for k, v in allergies.items() if v == 1])

    def process_menu_section(section):
        """
        Processes a menu section by identifying dishes and appending allergen information.
    
        Args:
            section (str): A string containing a section of the menu to process.
    
        Returns:
            str: The processed menu section with allergen information appended 
                 at the end of the section.
        """
        allergens_summary = []

        def add_allergen(match):
            """
            Extracts a dish name from a regex match, finds its allergens, and appends them 
            to the allergen summary.
    
            Args:
                match (re.Match): A regex match object containing a dish name.
    
            Returns:
                str: The original dish name formatted as a list item.
            """
            dishe = match.group(1).strip()
            allergenes = find_allergens(dishe)
            if allergenes:
                allergens_summary.append(f"- {dishe}: {allergenes}")
            return f"- {dishe}"

        # Add allergens to menu items in the section
        pattern = r"- ([^\n]+)"
        section_with_dishes = re.sub(pattern, add_allergen, section)

        # Append allergens summary to the section
        summary_text = "Allergènes :\n" + "\n".join(allergens_summary) + "\n\n"
        return section_with_dishes + summary_text

    # Split the menu into sections based on "Menu du"
    menu_sections = re.split(r"(?=Menu du)", menu)
    processed_sections = [process_menu_section(section) for section in menu_sections if section.strip()]

    return "\n".join(processed_sections)


def get_menu(question):
    """
    Retrieves and cleans the menu for a specific restaurant based on the user's question.

    Args:
        question (str): The user's query containing restaurant or meal-related information.

    Returns:
        tuple: A tuple containing:
            - str: The cleaned menu with allergen information.
            - list: A list of restaurant names associated with the retrieved menu.
    """
    error = False # Flag to indicate if an error occurs during menu retrieval

    # Extract links to restaurant pages and their names based on the user's question
    links, restaurants_name = get_link(question)

     # Check if any link retrieval resulted in an error
    for link in links:
        if link == "Error":
            cleaned_menu = "Restaurant not found"
            error = True
            break # Exit the loop if an error occurs

    # Determine the meal type (lunch or dinner) based on the user's question
    meal = get_hours_meal(question)
    if error == False:   # Proceed only if no error occurred during link retrieval
         # Determine if the menu is for today or another date
        if get_day(question) == 'today':
            # Scrape menus for today
            scrap_menus = get_menu_bs_unique_today(links, restaurants_name, meal)
        else: 
            # Scrape menus for all available days
            scrap_menus = get_menu_bs_unique_all_day(links, restaurants_name, meal)

        # Combine all scraped menus into a single strin
        dirty_menu = ""
        for sm in scrap_menus:
            dirty_menu += "\n \n" + sm

        # Clean the menu and add allergen information
        cleaned_menu = add_allergens(dirty_menu.replace(",", "\n-"))
        
    return cleaned_menu, restaurants_name

def change_context(question, restaurant_name):
    """
    Determines whether the context has changed by comparing the current restaurant 
    mentioned in the question with the previously selected restaurant.

    Args:
        question (str): The user's query, which may specify a new restaurant.
        restaurant_name (str): The previously selected restaurant's name.

    Returns:
        bool: True if the context has changed (i.e., a new restaurant is identified),
              otherwise True (indicating no significant context change).
    """
    # List of predefined restaurant names for comparison
    vec_resto = ["Pege", "Gallia", "Esplanade", "Paul appell", "32", "Lannexe", 
                     "Illkirch", "Mini r", "Cronenbourg", "Cristal shop"]

    # Initialize the SentenceTransformer model for computing similarity
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

    # Extract location-related entities from the question using the HF_model function
    mod = HF_model("loc", question)
    
    if mod:
        loc = [] # List to store detected restaurant names
        for m in mod:
            if m["score"] > 0.6: # Consider only entities with high confidence
                sim_score = []
                # Compute similarity scores between detected entities and predefined restaurant names
                for j in range(len(vec_resto)):
                    embeddings1 = model.encode(m["word"], convert_to_tensor=True)
                    embeddings2 = model.encode([vec_resto[j]], convert_to_tensor=True)
                    sim_score.append(torch.nn.functional.cosine_similarity(embeddings1, embeddings2).item())

                # Check if the highest similarity score exceeds the threshold
                if max(sim_score) < 0.5: # Index of the most similar restaurant
                    loc = None # No matching restaurant found
                else:
                    k = sim_score.index(max(sim_score))
                    loc.append(vec_resto[k]) # Append the detected restaurant name
            else:
                loc = None # Ignore entities with low confidence
    else:
        loc = None # No entities detected

    # Compare the detected restaurant with the previously selected one
    if loc != None and loc != restaurant_name:
        menu, restaurant_name = get_menu(question) # Update the menu and context
        context = True
    else:
        context = False # Assume the context hasn't changed

    return context

def rag(question, llm, language):
    """
    Implements a Retrieval-Augmented Generation (RAG) pipeline to answer questions
    about university restaurant menus, integrating retrieval and language model generation.

    Args:
        question (str): The user's query about a restaurant menu.
        llm: The language model instance used for generating answers (e.g., OpenAI or similar).
        language (str): The target language for the response (e.g., "en", "fr").

    Returns:
        A retrieval-augmented generation chain (rag_chain) capable of answering the question.
    """
    # Retrieve the menu and associated restaurant name based on the question
    menu, restaurant_name = get_menu(question)
    menus = translate_text(menu, language) # Translate the menu content into the specified language
    
    # Split the menu text into smaller chunks for efficient retrieval
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_text(menus)

    # Convert each text chunk into a `Document` object for processing
    documents = [Document(page_content=split) for split in splits]

    # Create a VectorStore for storing and retrieving menu documents
    vectorstore = InMemoryVectorStore.from_documents(
        documents=documents, embedding=OpenAIEmbeddings()
    )
    retriever = vectorstore.as_retriever() # Enable retrieval capabilities

    # Prompt
    system_prompt = (
        "You are an assistant for question-answering tasks about the menu of university restaurant. "
        "If you don't specify a specific dish, you should always give today's meal or the nearest one. "
        "If I ask you a question about a restaurant and you don't have the menu of this restaurant, say: 'No context'."
        "If you are unable to provide specific menu information for a restaurant for a date, say : 'No context'."
        "Use the following pieces of retrieved context to answer the question. "
        "Use bullet points when it's necessary. "
        "The menu will be sent to you in markdown text format. After the menu, you find the allergies part. Never show the allergen part in your answer. "
        "You're also an allergy specialist. Allergies are explained in brackets. If there are allergens, you must write a message at the end, for example: ‘Warning! Allergens such as lactose or hazelnuts may be present in this menu'. "
        "When I ask you about allergies, always answer about the allergies of the menu that we talked about before, never all the allergies of all menus."
    )

    # Define the prompt template: instructions, retrieved menu and question
    prompt_template = ChatPromptTemplate.from_messages(
        [("system", system_prompt + "\n\n{context}"), ("human", "{input}")]
    )

    # Create a chain to combine retrieved documents and generate an answer
    question_answer_chain = create_stuff_documents_chain(llm, prompt_template)
    # Build the final RAG chain using the retriever and the answer generation chain
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    return rag_chain

def translate_text(text, target_language):
    """
    Translates the given text into the specified target language using Google Cloud Translate API.

    Args:
        text (str): The text to be translated.
        target_language (str): The language code for the target language (e.g., "en" for English, "fr" for French).

    Returns:
        str: The translated text.
    """
    
    translate_client = translate.Client()
    result = translate_client.translate(text, target_language=target_language)
    return result["translatedText"]


def detect_language(text):
    """
    Detects the language of the given text using Google Cloud Translate API.

    Args:
        text (str): The text whose language needs to be identified.

    Returns:
        str: The language code of the detected language (e.g., "en" for English, "fr" for French).
    """

    translate_client = translate.Client()
    result = translate_client.detect_language(text)['language']
    return result