"""
Lab Objective:
1.To implement a multi-agent AI workflow using Semantic Kernel and Azure OpenAI for customer service automation.
2.The program demonstrates agent orchestration, plugin delegation, and function invocation logging for refund and logistics scenarios.
3.It enables triage of user queries and showcases transparent, modular agent interactions in a conversational thread.

"""

import asyncio
import os
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.agents import ChatCompletionAgent, ChatHistoryAgentThread
from semantic_kernel.kernel import Kernel
from semantic_kernel.filters import FilterTypes, FunctionInvocationContext

# Set Azure OpenAI environment variables
os.environ["AZURE_OPENAI_ENDPOINT"] = "https://xxxxxxxx.openai.azure.com/"
os.environ["AZURE_OPENAI_API_KEY"] = "xxxxxxxxxxxxxxxxxxx"
os.environ["AZURE_OPENAI_API_VERSION"] = "2024-12-01-preview"
os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT_NAME"] = "gpt-5"

# Initialize Azure OpenAI service
azure_openai_service = AzureChatCompletion()


# Define function invocation filter
# The function_invocation_filter is registered with the Kernel to monitor and
# log every function (agent) invocation that happens during a conversation. It helps you:
# Debug agent behavior
# Trace which agent was called
# Inspect the input messages and output responses
async def function_invocation_filter(context: FunctionInvocationContext, next):
    if "messages" not in context.arguments:
        await next(context)
        return
    print(
        f"---> Agent [{context.function.name}] called with messages: {context.arguments['messages']}"
    )
    await next(context)
    print(f"---> Response from agent [{context.function.name}]: {context.result.value}")


# Create kernel and add filter
kernel = Kernel()
kernel.add_filter(FilterTypes.FUNCTION_INVOCATION, function_invocation_filter)

# Define refund agent
refund_agent = ChatCompletionAgent(
    service=azure_openai_service,
    name="refund_agent",
    instructions=(
        "You specialize in addressing customer inquiries regarding refunds for broken or returned products.\n"
        "For example, if required, you can refund a customer the price of a product, given a successful return. "
        "For this, you'll need the order id and for sake of now, just always say that the payment has been issued."
    ),
)

# Define logistics agent
logistics_agent = ChatCompletionAgent(
    service=azure_openai_service,
    name="logistics_agent",
    instructions=(
        "You specialize in handling logistics for product shipments and returns.\n"
        "You can create an order for customer (requires customer id and product id(s)).\n"
        "You can also schedule the return of a product from a customer (requires order id and pickup date)."
    ),
)

# Define customer agent with plugins
customer_agent = ChatCompletionAgent(
    service=azure_openai_service,
    kernel=kernel,
    name="customer_agent",
    instructions=(
        "Your role is to triage the customer inquiries to the appropriate agent.\n"
        "When a user returns a product, schedule the logistics and refund.\n"
        "When a user wants to place an order, use the logistics agent."
    ),
    plugins=[refund_agent, logistics_agent],
)


# Main async function to run the conversation
async def main():
    messages = [
        "hi, i want to return an order",
        "the order id is 123 and please pick it up on May 10, 2025",
    ]
    thread: ChatHistoryAgentThread = None

    for message in messages:
        print("*** User:", message)
        response = await customer_agent.get_response(messages=message, thread=thread)
        thread = response.thread
        print("*** Agent:", response.content)


# Run the async main function
if __name__ == "__main__":
    asyncio.run(main())
