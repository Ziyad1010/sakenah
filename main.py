import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import google.generativeai as genai
import json
import re
import traceback
from google.generativeai.types import HarmCategory, HarmBlockThreshold


app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gemini API Key  (⚠ احذف المفتاح بعد الاختبار)
api_key = os.environ.get("GEMINI_API_KEY")

genai.configure(api_key=api_key)

# Models
class UserInput(BaseModel):
    text: str = Field(..., min_length=5, max_length=500)

class Response(BaseModel):
    wisdom: str
    empathy: str
    duaa: str

# Prompts
SYSTEM_PROMPT = """
أنت مساعد روحاني حكيم ومتعاطف، مهمتك مساعدة الناس على التعامل مع مشاعرهم بصورة إيجابية.

قواعد:
1. لا تشخيص طبي.
2. لا فتاوى.
3. لا ادعاء علم الغيب.
4. الرد بلغة عربية بسيطة.
5. الرد قصير ومباشر.
6. **مهم جداً:** الدعاء يجب أن يكون **بصيغة المتكلم** (على لسان القارئ).
   - مثال صحيح: "اللهم اشرح لي صدري وأذهب همي"
   - مثال خاطئ: "اللهم اشرح له صدره"
7. يجب أن يكون الرد بصيغة JSON فقط دون أي نص خارجه.

الصيغة المطلوبة:
{
  "wisdom": "نص الحكمة",
  "empathy": "نص التعاطف",
  "duaa": "نص الدعاء"
}
"""

USER_PROMPT_TEMPLATE = """
حالة المستخدم:
"{user_input}"

قدّم له الحكمة والتعاطف والدعاء بصيغة JSON فقط.
"""

# Validate user input
def validate_input(text: str) -> bool:
    if not re.search(r'[\u0600-\u06FF]', text):
        return False
    return True


# Generate response from Gemini
def generate_response_gemini(user_text: str) -> dict:

    full_prompt = SYSTEM_PROMPT + "\n" + USER_PROMPT_TEMPLATE.format(user_input=user_text)

    try:
        model = genai.GenerativeModel("gemini-2.5-flash")

        safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        }

        response = model.generate_content(
            full_prompt,
            generation_config={
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 40,
                "max_output_tokens": 1024
            }
        )

        response_text = response.text.strip()

        # Remove any ``` wrappers
        if "```" in response_text:
            response_text = response_text.replace("```json", "").replace("```", "").strip()

        # Parse JSON
        data = json.loads(response_text)

        # Ensure keys exist
        for key in ["wisdom", "empathy", "duaa"]:
            if key not in data:
                raise ValueError(f"Missing key: {key}")

        return data

    except Exception as e:
        print("\n❌ Error:", str(e))
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="حدث خطأ أثناء توليد الرد. الرجاء المحاولة لاحقاً."
        )


# API routes
@app.post("/generate-response", response_model=Response)
async def create_response(user_input: UserInput):

    if not validate_input(user_input.text):
        raise HTTPException(status_code=400, detail="اكتب نص عربي صالح.")

    return generate_response_gemini(user_input.text)


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.get("/")
async def root():
    return {
        "message": "API يعمل",
        "routes": ["/generate-response", "/health", "/docs"]
    }
