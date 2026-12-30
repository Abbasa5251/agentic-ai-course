from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv()

# class ResponseFormat(BaseModel):
#     location: str
#     temperature: str
#     humidity: str
#     summary: str = "No summary available."


@tool("get_weather_info", description="Get weather information for the specified location.")
def get_weather_info(location: str) -> str:
    "Get weather information for the specified location."
    return f"Temperature at {location} is 25 celsius. Humidity is 60%."


model = init_chat_model(
    "openrouter:openai/gpt-oss-20b",
    max_retries=3,
    # timeout=300,
    temperature=0.7,
)

model = model.bind_tools([get_weather_info])
# .with_structured_output(ResponseFormat)

messages = [
    {"role": "user", "content": "What is the weather in New York?"}
]

ai_msg = model.invoke(messages)
messages.append(ai_msg)

for tool_call in ai_msg.tool_calls:
    tool_result = get_weather_info.invoke(tool_call)
    messages.append(tool_result)

response = model.invoke(messages)
print(response.text)

# for tool_call in response.tool_calls:
#     print(tool_call)
# print(response.location)
# print(response.temperature)
# print(response.humidity)
# print(response.summary)
