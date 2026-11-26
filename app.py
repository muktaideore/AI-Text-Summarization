# from fastapi import FastAPI, Request, Response, HTTPException

# from pydantic import BasModel
# from transformers import T5ForConditionalGeneration, T5Tokenizer
# import torch
# import re
# from fastapi.templating import Jinja2Templates
# from fastapi.responses import HTMLResponse
# from fastapi.staticfiles import StaticFiles
# #initialize the FastAPI app
# app= FastAPI(title="text Summerize App", description="Text Summerization using T5", version="1.0")
#  #model & tokenizer
# model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model-20261104T120200Z-1-001")
# tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model-20261104T120200Z-1-001")

# #device
# if torch.backends.mps.is_available():
#     device = torch.device("mps")
# elif torch.cuda.is_available():
#     device = torch.device("cuda")
# else:
#     device = torch.device("cpu")

# model.to(device)
# #templates = Jinja2Templates(directory="templates")
# templates = Jinja2Templates(directory=".")

# #input
# class DialogInput(BasModel):
#     dialogue: str

# def clean_data(text):
#     text=re.sub(r"\r\n", " ", text)
#     text=re.sub(r"\s+", " ", text)
#     text=re.sub(r"<.*?>", " ", text)
#     text=text.strip().lower()
#     return text


# def summarize_dialogue(dialogue : str) -> str:
#   dialogue= clean_data(dialogue)#clean

#   #tokenize
#   inputs = tokenizer(
#       dialogue,
#       padding="max_length",
#       max_length=512,
#       truncation=True,
#       return_tensors="pt"
#   ).to(device)
#   #generate the summary =>token ids
#   model.to(device)
#   targets = model.generate(
#       input_ids= inputs["input_ids"],
#       attention_mask= inputs["attention_mask"],
#       max_length=150,
#       num_beams=4,
#       early_stopping=True
#   )
#   #decode our output
#   summary = tokenizer.decode(
#       targets[0],
#       skip_special_tokens=True

#   )# EOS, SEP
#   return summary

# #API endpoint for summarization
# @app.post("/summarize/")
# async def summarize(dialogue_input:DialogInput):
#     summary = summarize_dialogue(dialogue_input.dialogue)
#     return {"summary": summary}
# @app.get("/", response_class=HTMLResponse)
# async def home(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})


from pathlib import Path

from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re

from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse


# Initialize the FastAPI app
app = FastAPI(
    title="Text Summarizer App",
    description="Text Summarization using T5",
    version="1.0"
)


# Model and tokenizer path
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "saved_summary_model-20261104T120200Z-1-001" / "saved_summary_model"

# Check model directory
if not MODEL_PATH.is_dir():
    raise FileNotFoundError(
        f"Model directory not found: {MODEL_PATH}"
    )

# Check model weights
if not (
    (MODEL_PATH / "model.safetensors").is_file()
    or (MODEL_PATH / "pytorch_model.bin").is_file()
):
    raise FileNotFoundError(
        f"Model weights not found inside: {MODEL_PATH}"
    )


# Device configuration
if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


# Load trained T5 model and tokenizer
print("Loading trained T5 model...")

model = T5ForConditionalGeneration.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

tokenizer = T5Tokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

model.to(device)
model.eval()

print(f"Model loaded successfully on {device}")


# Templates directory
templates = Jinja2Templates(
    directory=str(BASE_DIR)
)


# Input model
class DialogInput(BaseModel):
    dialogue: str


# Clean input text
def clean_data(text):

    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.strip().lower()

    return text


# Summarization function
def summarize_dialogue(dialogue: str) -> str:

    if not dialogue or not dialogue.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter some dialogue."
        )

    dialogue = clean_data(dialogue)

    # Tokenize input
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    # Generate summary
    with torch.no_grad():

        targets = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=150,
            num_beams=4,
            early_stopping=True
        )

    # Decode output
    summary = tokenizer.decode(
        targets[0],
        skip_special_tokens=True
    )

    return summary


# API endpoint for summarization
@app.post("/summarize/")
async def summarize(dialogue_input: DialogInput):

    summary = summarize_dialogue(
        dialogue_input.dialogue
    )

    return {
        "summary": summary
    }


# Home page
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )