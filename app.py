import gradio as gr
from transformers import pipeline

ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")


def run_ner(text):
    if not text.strip():
        return "Please enter some text."

    results = ner(text)

    if not results:
        return "No entities found."

    output = ""
    for entity in results:
        output += f"Entity: {entity['word']:<20} Type: {entity['entity_group']:<6} Score: {round(entity['score'] * 100, 2)}%\n"

    return output


demo = gr.Interface(
    fn=run_ner,
    inputs=gr.Textbox(lines=5, placeholder="e.g. Apple was founded by Steve Jobs in California.", label="Enter Text"),
    outputs=gr.Textbox(label="Detected Entities"),
    title="Named Entity Recognition",
    description="Detects Persons, Organizations, Locations and Miscellaneous entities from text.",
    examples=[
        ["Apple was founded by Steve Jobs in Cupertino, California."],
        ["Elon Musk is the CEO of Tesla and SpaceX in Austin, Texas."],
        ["The United Nations was established in New York City in 1945."],
    ]
)

demo.launch()