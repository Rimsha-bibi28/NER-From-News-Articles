import streamlit as st
import spacy
import pandas as pd
import base64

@st.cache_resource
def load_model():
    return spacy.load("./output/model-best")

nlp = load_model()

st.title("Named Entity Recognition (NER) App")
st.write("This app uses your custom-trained spaCy NER model.")

text_input = st.text_area("Enter a sentence", "Barack Obama founded a company in California.")

if st.button("Analyze"):
    doc = nlp(text_input)
    if doc.ents:
        st.subheader("Extracted Entities:")
        entity_data = []
        for ent in doc.ents:
            st.markdown(f"<span style='background-color:#ffd54f; padding:3px'>{ent.text}</span> → {ent.label_}", unsafe_allow_html=True)
            entity_data.append((ent.text, ent.label_))

        df = pd.DataFrame(entity_data, columns=["Entity", "Label"])
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="entities.csv">Download Entities as CSV</a>'
        st.markdown(href, unsafe_allow_html=True)
    else:
        st.write("No named entities found.")
