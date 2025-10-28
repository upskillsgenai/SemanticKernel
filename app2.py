"""
Lab Objective:
1.To implement a multi-agent conversational system using Semantic Kernel and Azure OpenAI for collaborative response generation.
2.The program demonstrates agent orchestration with sequential selection and termination strategies in a group chat setting.
3.It showcases how diverse agent personas (factual and creative) can jointly address complex queries like climate change.

"""

import asyncio
import os
from semantic_kernel.kernel import Kernel
from semantic_kernel.agents import AgentGroupChat, ChatCompletionAgent
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.agents.strategies import (
    DefaultTerminationStrategy,
    SequentialSelectionStrategy,
)

# Set Azure OpenAI environment variables
os.environ["AZURE_OPENAI_ENDPOINT"] = "https://xxxxxxxxxxx.openai.azure.com/"
os.environ["AZURE_OPENAI_API_KEY"] = "xxxxxxxxxxxxxxxxxxxxxxx"
os.environ["AZURE_OPENAI_API_VERSION"] = "2024-12-01-preview"
os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT_NAME"] = "gpt-4o-mini"

# Initialize kernel and Azure OpenAI service
kernel = Kernel()
azure_openai_service = AzureChatCompletion()

# Create two agents with different perspectives
agent_factual = ChatCompletionAgent(
    kernel=kernel,
    service=azure_openai_service,
    name="Factual",
    instructions=(
        "You are a fact-based agent who provides accurate and concise information. "
        "Always stick to verified facts and cite sources when possible. "
        "Keep your responses very concise, clear and straightforward."
    ),
)

agent_creative = ChatCompletionAgent(
    kernel=kernel,
    service=azure_openai_service,
    name="Creative",
    instructions=(
        "You are a creative agent who thinks outside the box. "
        "Offer innovative perspectives and unique ideas. "
        "Feel free to brainstorm and suggest creative solutions. "
        "Keep your responses very concise, imaginative and engaging."
    ),
)

# Create a group chat with sequential selection and termination strategy
simple_group_chat = AgentGroupChat(
    agents=[agent_factual, agent_creative],
    selection_strategy=SequentialSelectionStrategy(initial_agent=agent_factual),
    termination_strategy=DefaultTerminationStrategy(maximum_iterations=2),
)

print(f"Created a simple group chat with {len(simple_group_chat.agents)} agents")
print(
    f"Maximum iterations: {simple_group_chat.termination_strategy.maximum_iterations}"
)


# Define async function to run the group chat
async def run_group_chat(group_chat: AgentGroupChat, question: str):
    await group_chat.add_chat_message(question)

    async for response in group_chat.invoke():
        print(f"*** {response.role} - {response.name or '*'}: '{response.content}'")

    print(f"*** History length: {len(group_chat.history)}")
    return group_chat.history


# Run the group chat with a test question
if __name__ == "__main__":
    question = "What are some approaches to address climate change?"
    asyncio.run(run_group_chat(simple_group_chat, question))
