import re
import pypdf
import mlflow

reader = pypdf.PdfReader("./data/CV_Elmahdi_Bahadia-2.pdf")

resume_text = ""
for page in reader.pages:
    resume_text += page.extract_text()

#print("==========Befor Cleaning===========")
#print(resume_text)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

clean_resume_text = clean_text(resume_text)

#print("==========After Cleaning===========")
#print(clean_resume_text)


mlflow.set_experiment("Resume Skills Extraction Prompt Evaluation")