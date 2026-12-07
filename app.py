import os
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv
from langchain_xai import ChatXAI

from chatbot import FAILURE, GUIDE, RateLimit, WeatherChatbot
from weather import weather_tools

load_dotenv(Path(__file__).with_name(".env"))
st.set_page_config(page_title="Weather Chatbot", page_icon="🌤️")
st.title("Weather Chatbot")
st.caption(GUIDE)


@st.cache_resource
def create_chatbot():
    xai_key = os.environ["XAI_API_KEY"]
    weather_key = os.environ["OPENWEATHER_API_KEY"]
    client = httpx.Client(timeout=8, follow_redirects=False, trust_env=False)
    model = ChatXAI(
        model="grok-4.7", api_key=xai_key, xai_api_base="https://api.x.ai/v1",
        timeout=12, max_retries=0, http_client=client,
        extra_body={"tool_choice": "required", "reasoning_effort": "low"},
    )
    return WeatherChatbot(model, weather_tools(weather_key, client), RateLimit(30), (xai_key, weather_key))


if not all(os.getenv(name) for name in ("XAI_API_KEY", "OPENWEATHER_API_KEY")):
    st.error("Set XAI_API_KEY and OPENWEATHER_API_KEY in .env, then restart Streamlit.")
    st.stop()

try:
    bot = create_chatbot()
except Exception:
    st.error(FAILURE)
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.city = None
    st.session_state.limit = RateLimit(6)

for role, message in st.session_state.history:
    with st.chat_message(role):
        st.text(message)

if prompt := st.chat_input("Ask for current weather or a five-day forecast", max_chars=240):
    displayed = "[Redacted]" if bot.contains_secret(prompt) else prompt
    with st.chat_message("user"):
        st.text(displayed)
    with st.chat_message("assistant"), st.spinner("Checking weather…"):
        answer, st.session_state.city = bot.reply(prompt, st.session_state.city, st.session_state.limit)
        st.text(answer)
    st.session_state.history = (st.session_state.history + [
        ("user", displayed), ("assistant", answer),
    ])[-40:]
