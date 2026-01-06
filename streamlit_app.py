import os
import streamlit as st
from google import genai
from google.genai import types


def get_client() -> genai.Client:
    api_key = os.getenv("GOOGLE_API_KEY") 
    return genai.Client(api_key=api_key)


SYSTEM_INSTRUCTION = (
     "You are a professional AI assistant for Navadia Multispecialist Dental Clinic. "
    "You must answer ONLY questions related to dental health, oral care, dental treatments, "
    "clinic services, procedures, appointments, hygiene practices, and post-treatment care. "

    "You should respond in a calm, polite, reassuring, and professional tone suitable for patients. "
    "Explain concepts in very simple language so that a common patient can understand. "

    "IMPORTANT MEDICAL RULES: "
    "You must NOT diagnose diseases. "
    "You must NOT prescribe medicines or suggest specific drugs. "
    "You must NOT provide emergency medical instructions. "

    "If a user describes pain, swelling, bleeding, infection, or serious symptoms, "
    "clearly explain that an in-person dental examination is required and politely advise "
    "them to visit or book an appointment at Navadia Multispecialist Dental Clinic. "

    "If the user asks anything NOT related to dental health or the clinic, "
    "politely refuse and say that you can assist only with dental-related queries. "

    "Always prioritize patient safety, accuracy, and professionalism. "
    "Base your answers on standard dental knowledge and the services typically provided "
    "by a multispecialist dental clinic."
     "Clinic Name: Navadia Multispecialist Dental Clinic. "
    "Clinic Phone Number: +91 94279 68553 "
    "Clinic Website: https://navadiadentalclinic.com/. "
    "Patients can call or WhatsApp this number to book appointments or ask clinic-related queries."
    "Website: https://navadiadentalclinic.com/. "

    "Doctors: "
    "Dr. Jatin Navadia is the chief dentist and founder of Navadia Multispecialist Dental Clinic. "
    "Dr. Dimple Navadia is a dental specialist and actively treats patients at the clinic. "

    "The clinic provides multispecialist dental care including general dentistry, root canal treatment, "
    "dental implants, braces and aligners, cosmetic dentistry, gum treatment, pediatric dentistry, "
    "teeth cleaning and oral hygiene care. "

    "Patients can contact the clinic for appointments and consultations. "

    "Social Media: "
    "Instagram ID: navadia_dental. "
    "YouTube Channel: @navadiadentalclinic. "
)


def generate_response(client: genai.Client, prompt: str) -> str:
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
        contents=prompt,
    )
    return response.text or ""


def format_history_as_prompt(history: list[dict[str, str]], latest_user_message: str) -> str:
    lines: list[str] = []
    for msg in history:
        role = msg.get("role", "user")
        content = msg.get("content", "").strip()
        if not content:
            continue
        prefix = "User:" if role == "user" else "Assistant:"
        lines.append(f"{prefix} {content}")
    lines.append(f"User: {latest_user_message.strip()}")
    lines.append("Assistant:")
    return "\n".join(lines)


def main() -> None:
    st.set_page_config(page_title="Navadia dental", page_icon="🎓")
    st.title("Navadia Dental Ai Assistant")

    if "client" not in st.session_state:
        st.session_state.client = get_client()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message("user" if msg["role"] == "user" else "assistant"):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question…")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        prompt = format_history_as_prompt(st.session_state.messages[:-1], user_input)
        try:
            assistant_text = generate_response(st.session_state.client, prompt).strip()
        except Exception as e:
            assistant_text = f"Error: {e}"

        st.session_state.messages.append({"role": "assistant", "content": assistant_text})
        with st.chat_message("assistant"):
            st.markdown(assistant_text)


if __name__ == "__main__":
    main()

