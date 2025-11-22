from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain.messages import HumanMessage, SystemMessage
load_dotenv()
model = init_chat_model("mistral-small-latest")

sysmsg = SystemMessage("Ты ученый в области computer science, а именно в теории формальных языков.")
message = HumanMessage("Что такое DFS?")

for chunk in model.stream([message]):
    print(chunk.text, end='')


